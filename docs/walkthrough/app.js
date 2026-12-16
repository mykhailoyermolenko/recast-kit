(() => {
  'use strict';

  const DATA = window.RECAST_DATA;
  if (!DATA) return;

  const LIMIT = DATA.band.noise_floor_max; // 0.76
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  // Single source of truth: read Obsidian Cinema Studio palette tokens from :root
  const rootStyle = getComputedStyle(document.documentElement);
  const tok = (name, fallback) => rootStyle.getPropertyValue(name).trim() || fallback;
  const C = {
    voidBg: tok('--bg-void', '#07080a'),
    surface: tok('--bg-surface', '#0d0f13'),
    surface2: tok('--bg-surface-2', '#13161d'),
    well: tok('--bg-well', '#080a0d'),
    textPrimary: tok('--text-primary', '#f4f6fa'),
    textSecondary: tok('--text-secondary', '#a3aab8'),
    textMuted: tok('--text-muted', '#8e96a6'),
    pass: tok('--signal-pass', '#34d399'),
    flag: tok('--signal-flag', '#ff6259'),
    delta: tok('--signal-delta', '#60a5fa'),
    warn: tok('--signal-warn', '#fbbf24'),
    overlap: tok('--overlap-bar', '#343b49'),
    lineSubtle: 'rgba(255, 255, 255, 0.08)',
    lineMid: 'rgba(255, 255, 255, 0.16)',
  };

  const fmt = (n, d = 2) => Number(n).toFixed(d);
  const esc = (s) => String(s).replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[ch]));

  /* ============================================================
     SHARED WAI-ARIA TABLIST KEYBOARD NAVIGATION
     ============================================================ */
  function bindTablistKeys(tablistEl) {
    if (!tablistEl) return;
    const getTabs = () => Array.from(tablistEl.querySelectorAll('[role="tab"]'));
    const syncRoving = () => {
      getTabs().forEach((t) => {
        t.setAttribute('tabindex', t.getAttribute('aria-selected') === 'true' ? '0' : '-1');
      });
    };
    syncRoving();
    tablistEl.addEventListener('click', () => requestAnimationFrame(syncRoving));
    tablistEl.addEventListener('keydown', (e) => {
      const tabs = getTabs();
      const idx = tabs.indexOf(document.activeElement);
      if (idx === -1) return;
      let next = -1;
      if (e.key === 'ArrowRight') next = (idx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') next = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = tabs.length - 1;
      if (next !== -1) {
        e.preventDefault();
        tabs[next].click();
        tabs[next].focus();
        syncRoving();
      }
    });
  }

  /* ============================================================
     1. COPY TO CLIPBOARD HELPER
     ============================================================ */
  function copyText(text, btn, labelEl, sourceEl) {
    const show = (msg, ok) => {
      const target = labelEl || btn;
      const prev = target.dataset.origLabel || target.textContent;
      target.dataset.origLabel = prev;
      if (ok) btn.classList.add('is-copied');
      target.textContent = msg;
      setTimeout(() => {
        btn.classList.remove('is-copied');
        target.textContent = prev;
      }, 1500);
    };
    // Both copy routes failed: select the command on the page so one keypress copies it.
    const failed = () => {
      if (!sourceEl || !window.getSelection) {
        show('Select & copy', false);
        return;
      }
      const range = document.createRange();
      range.selectNodeContents(sourceEl);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      const platform = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || '';
      const touch = window.matchMedia('(pointer: coarse)').matches;
      show(touch ? 'Text selected' : /mac/i.test(platform) ? 'Press ⌘C' : 'Press Ctrl+C', false);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text)
        .then(() => show('Copied', true))
        .catch(() => fallbackCopy(text, show, failed));
    } else {
      fallbackCopy(text, show, failed);
    }
  }

  function fallbackCopy(text, show, failed) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (_) { ok = false; }
    document.body.removeChild(ta);
    if (ok) show('Copied', true);
    else failed();
  }

  /* Shareable views: ?sample= opens the hero on a sample, ?clue= the loupe on a
     clue, ?table= and ?sort= the benchmark table. The hash follows the section
     last used, so a shared link lands there. replaceState keeps Back history
     clean; unknown values are ignored. */
  const pageQuery = new URLSearchParams(location.search);
  function updateUrl(params, hash) {
    const url = new URL(location.href);
    Object.entries(params).forEach(([key, value]) => {
      if (value == null) url.searchParams.delete(key);
      else url.searchParams.set(key, value);
    });
    if (hash) url.hash = hash;
    try { history.replaceState(history.state, '', url); } catch (_) { /* some sandboxed frames refuse */ }
  }

  /* ============================================================
     2. HERO INSTALL SWITCHER (FULL RUNNABLE COMMANDS)
     ============================================================ */
  const INSTALL_SNIPPETS = {
    cpu: {
      hint: 'About 3 s for a 5 s 720p clip on an 8-core laptop · Python 3.12+ and FFmpeg',
      raw: 'pip install "recast-kit[eval] @ git+https://github.com/mykhailoyermolenko/recast-kit.git"\nrecast tells your_clip.mp4',
      html: '<span class="install-prompt">$ </span>pip install "recast-kit[eval] @ git+https://github.com/<wbr>mykhailoyermolenko/<wbr>recast-kit.git"\n<span class="install-prompt">$ </span>recast tells your_clip.mp4',
    },
    gpu: {
      hint: 'Beta · A100 80 GB (Colab works), 60 GiB RAM, about 118 GiB disk',
      raw: 'pip install "recast-kit @ git+https://github.com/mykhailoyermolenko/recast-kit.git"\nrecast setup --cache /content/drive/MyDrive/recast-kit/models\nrecast inventory --source inputs --character examples/demo-character.json --manifest manifest.json',
      html: '<span class="install-prompt">$ </span>pip install "recast-kit @ git+https://github.com/<wbr>mykhailoyermolenko/<wbr>recast-kit.git"\n<span class="install-prompt">$ </span>recast setup --cache /content/drive/MyDrive/recast-kit/models\n<span class="install-prompt">$ </span>recast inventory --source inputs --character examples/demo-character.json --manifest manifest.json',
    },
  };

  let currentInstallMode = 'cpu';
  const installTabsEl = document.querySelector('.install-tabs');
  const installTabs = document.querySelectorAll('.install-tab');
  const installCode = document.getElementById('installCode');
  const installHint = document.getElementById('installHint');
  const heroCopyBtn = document.getElementById('heroCopyBtn');
  const heroCopyLabel = document.getElementById('heroCopyLabel');
  const installPanel = document.getElementById('install-panel');
  const heroPrimaryAction = document.getElementById('heroPrimaryAction');
  const heroPrimaryLabel = document.getElementById('heroPrimaryLabel');
  const heroSecondaryAction = document.getElementById('heroSecondaryAction');
  const heroSecondaryLabel = document.getElementById('heroSecondaryLabel');

  installHint.innerHTML = Object.keys(INSTALL_SNIPPETS)
    .map((m) => `<span class="install-variant" data-mode="${m}">${esc(INSTALL_SNIPPETS[m].hint)}</span>`).join('');
  installCode.innerHTML = Object.keys(INSTALL_SNIPPETS)
    .map((m) => `<span class="install-variant" data-mode="${m}">${INSTALL_SNIPPETS[m].html}</span>`).join('');

  /* The two snippets differ in height. Rather than reserve blank space for the
     taller one, the panel eases from its old height to the new one, so the
     content below glides instead of jumping. The new text fades in from the
     first frame, so it never visibly jumps as it reflows inside the panel.
     Reduced motion swaps instantly. */
  let installResizeTimer = null;
  let installFades = [];
  function endInstallResize() {
    clearTimeout(installResizeTimer);
    installPanel.classList.remove('is-resizing');
    installPanel.style.height = '';
  }
  installPanel.addEventListener('transitionend', (e) => {
    if (e.target === installPanel && e.propertyName === 'height') endInstallResize();
  });
  function fadeInInstallContent() {
    installFades.forEach((a) => a.cancel());
    installFades = [...installPanel.children, heroPrimaryLabel, heroSecondaryLabel]
      .map((el) => el.animate({ opacity: [0, 1] }, { duration: 180, easing: 'ease-out' }));
  }

  function renderInstallMode(mode, animate = false) {
    currentInstallMode = mode;
    if (installTabsEl) installTabsEl.dataset.mode = mode;
    installTabs.forEach((t) => t.setAttribute('aria-selected', String(t.dataset.mode === mode)));
    installPanel.setAttribute('aria-labelledby', mode === 'cpu' ? 'tab-cpu' : 'tab-gpu');

    const from = installPanel.getBoundingClientRect().height;
    endInstallResize();
    installPanel.querySelectorAll('.install-variant[data-mode]').forEach((el) => {
      el.hidden = el.dataset.mode !== mode;
    });
    if (animate && !reducedMotion.matches) {
      fadeInInstallContent();
      const to = installPanel.getBoundingClientRect().height;
      if (Math.abs(to - from) > 1) {
        installPanel.style.height = `${from}px`;
        installPanel.classList.add('is-resizing');
        installPanel.getBoundingClientRect();
        installPanel.style.height = `${to}px`;
        installResizeTimer = setTimeout(endInstallResize, 420);
      }
    }

    if (mode === 'gpu') {
      heroPrimaryAction.href = 'https://colab.research.google.com/github/mykhailoyermolenko/recast-kit/blob/main/notebooks/RecastKit_Colab.ipynb';
      heroPrimaryAction.target = '_blank';
      heroPrimaryAction.rel = 'noopener';
      heroPrimaryLabel.textContent = 'Open the A100 notebook';
      heroSecondaryAction.href = '#lab-resume';
      heroSecondaryAction.dataset.playResume = '';
      heroSecondaryLabel.textContent = 'Watch a disconnect recovery';
    } else {
      heroPrimaryAction.href = 'https://colab.research.google.com/github/mykhailoyermolenko/recast-kit/blob/main/notebooks/Try_the_checker.ipynb';
      heroPrimaryAction.target = '_blank';
      heroPrimaryAction.rel = 'noopener';
      heroPrimaryLabel.textContent = 'Try the checker free in Colab';
      heroSecondaryAction.href = '#checker';
      delete heroSecondaryAction.dataset.playResume;
      heroSecondaryLabel.textContent = 'See the 5 clues it checks';
    }
  }

  installTabs.forEach((tab) => {
    tab.addEventListener('click', () => renderInstallMode(tab.dataset.mode, true));
  });
  bindTablistKeys(installTabsEl);
  renderInstallMode('cpu');

  heroCopyBtn.addEventListener('click', () => {
    copyText(INSTALL_SNIPPETS[currentInstallMode].raw, heroCopyBtn, heroCopyLabel, installCode);
  });

  document.querySelectorAll('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', () => copyText(btn.dataset.copy, btn, null, document.getElementById(btn.dataset.copySource || '')));
  });

  /* ============================================================
     3. HERO 12-PRESET CALIBRATION CHART (LUMINOUS SVG + MOBILE LIST)
     ============================================================ */
  const heroPlotBay = document.getElementById('heroPlotBay');
  const heroChartHost = document.getElementById('heroChartHost');
  const heroMobileChart = document.getElementById('heroMobileChart');
  const heroPresetStrip = document.getElementById('heroPresetStrip');
  const roFloor = document.getElementById('roFloor');
  const roFloorNum = roFloor ? roFloor.querySelector('.tween-num') : null;
  const roFloorSr = roFloor ? roFloor.querySelector('.sr-only') : null;
  const roFace = document.getElementById('roFace');
  const roStatus = document.getElementById('roStatus');
  const heroStoryText = document.getElementById('heroStoryText');
  const grainCanvas = document.getElementById('grainCanvas');
  const grainTagSample = document.getElementById('grainTagSample');

  const HERO_STORY_COPY = {
    'iphone': 'The iPhone clip measured 0.00. Its processing leaves flat areas such as walls perfectly clean, so it sets the bottom of the phone range.',
    'android': 'The Android clip measured 0.76, the grainiest real footage we measured. Anything to the right of this line is grainier than both phones.',
    'ai_baseline': 'The untouched AI clip measured 0.69, already inside the 0.00 to 0.76 range of the two phone clips. Adding grain moves it out.',
    'pn-a-encode': 'A plain 4 Mbps re-encode stayed in range at 0.65 and kept face detail intact (1.00×). The best balance on this clip.',
    'pn-d-phonefile': 'Stayed in range at 0.47, but its light denoise made the face 17% softer (0.83×).',
    'cfr-b-standard': 'Measured 0.98, 28% above the Android clip. Its color grade looked best to us, but the grain it adds pushed the clip out of range.',
    'camsim-c-balanced': 'Measured 1.27, 67% above the Android clip. That much grain in flat shadows is more than either phone recorded.',
  };

  const PHONE_MAP = Object.fromEntries(DATA.phoneBand.map((r) => [
    r.file.includes('iphone') ? 'iphone' : r.file.includes('android') ? 'android' : 'ai_baseline',
    r,
  ]));

  const HERO_PRESET_NAMES = {
    'iphone': 'iPhone clip',
    'android': 'Android clip',
    'ai_baseline': 'Untouched AI clip',
    'pn-a-encode': 'Re-encode 4 Mbps',
    'pn-b-micro': 'Phone Native micro',
    'pn-c-handheld': 'Phone Native handheld',
    'pn-d-phonefile': 'Phone Native light denoise',
    'cfr-a-neutral-light': 'Camera Forensic neutral',
    'cfr-b-standard': 'Camera Forensic standard',
    'cfr-c-natural-full': 'Camera Forensic natural',
    'cfr-d-amber': 'Camera Forensic amber',
    'camsim-a-grain': 'CamSim grain',
    'camsim-b-subtle': 'CamSim subtle',
    'camsim-c-balanced': 'CamSim balanced',
    'camsim-d-generic': 'CamSim generic',
  };

  /* Tag names under the swatch. The two labeled dots keep their chart labels;
     the rest use their tool's name, as the preset pills do. */
  const HERO_SHORT_NAMES = {
    'iphone': 'iPhone',
    'android': 'Android',
    'ai_baseline': 'Untouched',
    'pn-a-encode': 'Re-encode',
    'pn-b-micro': 'Phone Native',
    'pn-c-handheld': 'Phone Native',
    'pn-d-phonefile': 'Light denoise',
    'cfr-a-neutral-light': 'Camera Forensic',
    'cfr-b-standard': 'Camera Forensic',
    'cfr-c-natural-full': 'Camera Forensic',
    'cfr-d-amber': 'Camera Forensic',
    'camsim-a-grain': 'CamSim',
    'camsim-b-subtle': 'CamSim',
    'camsim-c-balanced': 'CamSim',
    'camsim-d-generic': 'CamSim',
  };

  function swarmOffsets(xs, gap = 24) {
    const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
    const offsets = new Array(xs.length).fill(0);
    let group = [];
    for (let idx = 0; idx <= order.length; idx++) {
      const i = idx < order.length ? order[idx] : null;
      if (i !== null && group.length && xs[i] - xs[group[group.length - 1]] < gap) {
        group.push(i);
        continue;
      }
      group.forEach((j, rank) => {
        offsets[j] = (rank - (group.length - 1) / 2) * 14;
      });
      group = i !== null ? [i] : [];
    }
    return offsets;
  }

  const plotPoints = {};
  const plotOrder = [];
  let activeHeroId = 'ai_baseline';
  if (Object.prototype.hasOwnProperty.call(HERO_PRESET_NAMES, pageQuery.get('sample'))) activeHeroId = pageQuery.get('sample');
  let urlSample = activeHeroId;

  function buildHeroChart() {
    const W = 560;
    const H = 318;
    const x0 = 148;
    const x1 = 544;
    const vmax = 1.4;
    const top = 46;
    const bottom = 266;
    const sx = (v) => x0 + ((x1 - x0) * v) / vmax;

    const lanes = [
      { id: 'pn', name: 'Phone Native', y: 146, rows: DATA.presets.filter((r) => r.label.startsWith('pn-')) },
      { id: 'cfr', name: 'Camera Forensic', y: 194, rows: DATA.presets.filter((r) => r.label.startsWith('cfr-')) },
      { id: 'camsim', name: 'CamSim v2', y: 240, rows: DATA.presets.filter((r) => r.label.startsWith('camsim-')) },
    ];

    const flaggedFloors = DATA.presets.filter((r) => r.floor > LIMIT).map((r) => r.floor);
    const flLo = sx(Math.min(...flaggedFloors));
    const flHi = sx(Math.max(...flaggedFloors));

    const yPhone = 68;
    const yAi = 104;

    const pieces = [];
    pieces.push(
      `<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="Interactive noise floor chart: 12 finishing presets vs iPhone 0.00 and Android 0.76">`,
      '<defs>',
      '  <linearGradient id="phoneBandGrad" x1="0" y1="0" x2="0" y2="1">',
      `    <stop offset="0%" stop-color="${C.pass}" stop-opacity="0.14"/>`,
      `    <stop offset="100%" stop-color="${C.pass}" stop-opacity="0.02"/>`,
      '  </linearGradient>',
      '  <linearGradient id="overZoneGrad" x1="0" y1="0" x2="1" y2="0">',
      `    <stop offset="0%" stop-color="${C.flag}" stop-opacity="0.09"/>`,
      `    <stop offset="100%" stop-color="${C.flag}" stop-opacity="0.02"/>`,
      '  </linearGradient>',
      '  <pattern id="heroOverHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">',
      `    <line x1="0.5" y1="0" x2="0.5" y2="8" stroke="${C.textMuted}" stroke-opacity="0.22" stroke-width="1"/>`,
      '  </pattern>',
      '  <filter id="reticleGlow" x="-60%" y="-60%" width="220%" height="220%">',
      '    <feGaussianBlur stdDeviation="2.4" result="blur"/>',
      '    <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>',
      '  </filter>',
      '</defs>'
    );

    // Shaded phone range + hatched overshoot zone
    pieces.push(
      `<rect x="${x0}" y="${top}" width="${(sx(LIMIT) - x0).toFixed(1)}" height="${bottom - top}" rx="3" fill="url(#phoneBandGrad)"/>`,
      `<rect x="${sx(LIMIT).toFixed(1)}" y="${top}" width="${(x1 - sx(LIMIT)).toFixed(1)}" height="${bottom - top}" fill="url(#overZoneGrad)"/>`,
      `<rect x="${sx(LIMIT).toFixed(1)}" y="${top}" width="${(x1 - sx(LIMIT)).toFixed(1)}" height="${bottom - top}" fill="url(#heroOverHatch)"/>`,
      `<line x1="${x0}" y1="${top}" x2="${x0}" y2="${bottom}" stroke="${C.lineMid}" stroke-width="1"/>`,
      `<line x1="${sx(LIMIT).toFixed(1)}" y1="${top - 4}" x2="${sx(LIMIT).toFixed(1)}" y2="${bottom}" stroke="${C.textPrimary}" stroke-opacity="0.72" stroke-width="1.25"/>`
    );

    // Top dimension brackets with clean gap around 0.76
    const dim = (a, b, y, col) =>
      `<line x1="${a.toFixed(1)}" y1="${y}" x2="${b.toFixed(1)}" y2="${y}" stroke="${col}" stroke-opacity="0.85" stroke-width="1"/>` +
      `<line x1="${a.toFixed(1)}" y1="${y - 4}" x2="${a.toFixed(1)}" y2="${y + 4}" stroke="${col}" stroke-opacity="0.85" stroke-width="1"/>` +
      `<line x1="${b.toFixed(1)}" y1="${y - 4}" x2="${b.toFixed(1)}" y2="${y + 4}" stroke="${col}" stroke-opacity="0.85" stroke-width="1"/>`;

    pieces.push(
      dim(x0, sx(LIMIT) - 4, 32, C.pass),
      `<text x="${((x0 + sx(LIMIT) - 4) / 2).toFixed(1)}" y="19" text-anchor="middle" fill="${C.pass}" font-family="Inter, sans-serif" font-size="14" font-weight="600">Real phone range 0 to 0.76</text>`,
      dim(flLo + 4, flHi, 32, C.flag),
      `<text x="${((flLo + 4 + flHi) / 2).toFixed(1)}" y="19" text-anchor="middle" fill="${C.flag}" font-family="Inter, sans-serif" font-size="14" font-weight="600">10 of 12 too grainy</text>`
    );

    pieces.push(
      `<text x="2" y="${yPhone + 4}" fill="${C.textPrimary}" font-family="Inter, sans-serif" font-size="14" font-weight="500">Real phone clips</text>`
    );

    const addPoint = (id, x, y, meta, kind) => {
      plotPoints[id] = { id, x, y, ...meta };
      plotOrder.push(id);
      const isFlag = meta.floor > LIMIT;
      const fill = kind === 'ref' ? C.well : (isFlag ? C.flag : C.textPrimary);
      const stroke = kind === 'ref' ? C.pass : 'none';
      const sw = kind === 'ref' ? '1.8' : '0';
      const size = kind === 'ref' ? 9 : 10;
      const half = size / 2;
      pieces.push(
        `<g class="plot-hit" tabindex="${id === activeHeroId ? '0' : '-1'}" role="button" data-point-id="${esc(id)}" aria-label="${esc(meta.title)}: noise floor ${fmt(meta.floor)} (${esc(meta.status)})">` +
        `<title>${esc(meta.title)} · floor ${fmt(meta.floor)} · ${esc(meta.status)}</title>` +
        `<rect x="${(x - 14).toFixed(1)}" y="${(y - 14).toFixed(1)}" width="28" height="28" fill="transparent"/>` +
        `<rect class="plot-mark" x="${(x - half).toFixed(1)}" y="${(y - half).toFixed(1)}" width="${size}" height="${size}" rx="2.5" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>` +
        `</g>`
      );
    };

    const ipX = sx(PHONE_MAP.iphone.noise_floor);
    const anX = sx(PHONE_MAP.android.noise_floor);
    addPoint('iphone', ipX, yPhone, {
      title: HERO_PRESET_NAMES.iphone,
      floor: PHONE_MAP.iphone.noise_floor,
      face: 'ref',
      ssim: 'ref clip',
      status: 'Phone clip',
      pass: true,
    }, 'ref');
    pieces.push(`<text x="${(ipX + 10).toFixed(1)}" y="${yPhone + 4}" fill="${C.textSecondary}" font-family="JetBrains Mono, monospace" font-size="14">iPhone 0.00</text>`);

    addPoint('android', anX, yPhone, {
      title: HERO_PRESET_NAMES.android,
      floor: PHONE_MAP.android.noise_floor,
      face: 'ref',
      ssim: 'ref clip',
      status: 'Phone clip',
      pass: true,
    }, 'ref');
    // Placed right of 0.76 in open upper-right space so crosshair at 0.69 never cuts through digits
    pieces.push(`<text x="${(anX + 11).toFixed(1)}" y="${yPhone + 4}" fill="${C.textSecondary}" font-family="JetBrains Mono, monospace" font-size="14">Android 0.76</text>`);

    // Untouched AI clip
    const aiX = sx(PHONE_MAP.ai_baseline.noise_floor);
    pieces.push(
      `<text x="2" y="${yAi + 4}" fill="${C.textPrimary}" font-family="Inter, sans-serif" font-size="14" font-weight="500">AI clip, untouched</text>`,
      `<line x1="${aiX.toFixed(1)}" y1="${yAi + 7}" x2="${aiX.toFixed(1)}" y2="${bottom}" stroke="${C.lineMid}" stroke-width="1" stroke-dasharray="2 3"/>`,
      `<text x="${(aiX - 18).toFixed(1)}" y="${yAi + 4}" text-anchor="end" fill="${C.textSecondary}" font-family="JetBrains Mono, monospace" font-size="14">0.69</text>`
    );
    addPoint('ai_baseline', aiX, yAi, {
      title: HERO_PRESET_NAMES.ai_baseline,
      floor: PHONE_MAP.ai_baseline.noise_floor,
      face: '1.00×',
      ssim: 'baseline',
      status: 'In range',
      pass: true,
    }, 'data');

    // Three preset lanes
    lanes.forEach((lane) => {
      pieces.push(
        `<text x="2" y="${lane.y + 4}" fill="${C.textPrimary}" font-family="Inter, sans-serif" font-size="14" font-weight="500">${esc(lane.name)}</text>`,
        `<line x1="${x0}" y1="${lane.y}" x2="${x1}" y2="${lane.y}" stroke="${C.lineSubtle}" stroke-width="1" stroke-dasharray="2 4"/>`
      );
      const xs = lane.rows.map((r) => sx(r.floor));
      const dys = swarmOffsets(xs, 15);
      lane.rows.forEach((row, idx) => {
        const px = xs[idx];
        const py = lane.y + dys[idx];
        addPoint(row.label, px, py, {
          title: HERO_PRESET_NAMES[row.label] || row.label,
          floor: row.floor,
          face: `${fmt(row.face)}×`,
          ssim: `${fmt(row.ssim, 3)} · ${fmt(row.de, 1)}`,
          status: row.floor <= LIMIT ? 'In range' : `${Math.round(((row.floor - LIMIT) / LIMIT) * 100)}% grainier than Android`,
          pass: row.floor <= LIMIT,
        }, 'data');
      });
    });

    const enc = plotPoints['pn-a-encode'];
    const phf = plotPoints['pn-d-phonefile'];
    if (enc) {
      // Right-aligned directly under-left of 0.65 with a clean 10px vertical tick leader
      pieces.push(
        `<line x1="${enc.x.toFixed(1)}" y1="${(enc.y + 7).toFixed(1)}" x2="${enc.x.toFixed(1)}" y2="${(enc.y + 15).toFixed(1)}" stroke="${C.pass}" stroke-opacity="0.7" stroke-width="1"/>`,
        `<text x="${(enc.x - 4).toFixed(1)}" y="${(enc.y + 27).toFixed(1)}" text-anchor="end" fill="${C.pass}" font-family="JetBrains Mono, monospace" font-size="14">re-encode 0.65</text>`
      );
    }
    if (phf) {
      // Positioned cleanly to the left of 0.47 in open band space, well clear of 0.65 and 0.69
      pieces.push(
        `<text x="${(phf.x - 10).toFixed(1)}" y="${(phf.y + 4).toFixed(1)}" text-anchor="end" fill="${C.textSecondary}" font-family="JetBrains Mono, monospace" font-size="14">denoise 0.47</text>`
      );
    }

    // Axis
    pieces.push(`<line x1="${x0}" y1="${bottom}" x2="${x1}" y2="${bottom}" stroke="${C.lineMid}" stroke-width="1"/>`);
    [0, 0.25, 0.5, 0.75, 1.0, 1.25].forEach((v) => {
      const tx = sx(v);
      pieces.push(
        `<line x1="${tx.toFixed(1)}" y1="${bottom}" x2="${tx.toFixed(1)}" y2="${bottom + 5}" stroke="${C.lineMid}" stroke-width="1"/>`,
        `<text x="${tx.toFixed(1)}" y="${bottom + 20}" text-anchor="middle" fill="${C.textSecondary}" font-family="JetBrains Mono, monospace" font-size="14">${v === 0 ? '0' : fmt(v)}</text>`
      );
    });
    pieces.push(
      `<text x="${x0}" y="${H - 6}" fill="${C.textMuted}" font-family="Inter, sans-serif" font-size="14">Grain in flat areas (noise floor). Further right is grainier.</text>`
    );

    // Machined Platinum Optical Datum Crosshair (transform-only; zero muddy sRGB hue blend)
    pieces.push(
      `<g id="heroDatumLine" class="datum-line" pointer-events="none" style="color:${C.textPrimary};">` +
      `  <line x1="0" y1="${top}" x2="0" y2="${bottom}" stroke="currentColor" stroke-width="1.15" stroke-opacity="0.45"/>` +
      `</g>`,
      `<g id="heroDatumRing" class="datum-ring" pointer-events="none" filter="url(#reticleGlow)" style="color:${C.textPrimary};">` +
      `  <rect x="-9" y="-9" width="18" height="18" rx="4" fill="none" stroke="currentColor" stroke-width="1.65"/>` +
      `  <line x1="0" y1="-14" x2="0" y2="-9" stroke="currentColor" stroke-width="1.2"/>` +
      `  <line x1="0" y1="9" x2="0" y2="14" stroke="currentColor" stroke-width="1.2"/>` +
      `  <line x1="-14" y1="0" x2="-9" y2="0" stroke="currentColor" stroke-width="1.2"/>` +
      `  <line x1="9" y1="0" x2="14" y2="0" stroke="currentColor" stroke-width="1.2"/>` +
      `</g>`,
      '</svg>'
    );

    heroChartHost.innerHTML = pieces.join('\n');

    const hitEls = Array.from(heroChartHost.querySelectorAll('.plot-hit'));
    hitEls.forEach((el) => {
      const id = el.dataset.pointId;
      el.addEventListener('click', () => selectHeroPoint(id));
      el.addEventListener('keydown', (e) => {
        const idx = plotOrder.indexOf(id);
        let nextIdx = -1;
        if (e.key === 'ArrowRight' || e.key === 'ArrowDown') nextIdx = (idx + 1) % plotOrder.length;
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') nextIdx = (idx - 1 + plotOrder.length) % plotOrder.length;
        else if (e.key === 'Home') nextIdx = 0;
        else if (e.key === 'End') nextIdx = plotOrder.length - 1;
        else if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          selectHeroPoint(id);
          return;
        }
        if (nextIdx !== -1) {
          e.preventDefault();
          const nextId = plotOrder[nextIdx];
          selectHeroPoint(nextId);
          const nextEl = heroChartHost.querySelector(`[data-point-id="${nextId}"]`);
          if (nextEl) nextEl.focus();
        }
      });
    });

    // Dedicated mobile calibration bar list (<= 640px): flush hairline rows with labeled 0.76 ceiling
    const mobIds = ['iphone', 'pn-a-encode', 'ai_baseline', 'android', 'cfr-b-standard', 'camsim-c-balanced'];
    const limitPct = ((LIMIT / 1.4) * 100).toFixed(1);
    heroMobileChart.innerHTML = `
      <div class="mob-plot-head" aria-hidden="true">
        <span>Sample</span>
        <span>Phone max</span>
        <span style="text-align:right;">Grain</span>
      </div>` +
      mobIds.map((id) => {
        const pt = plotPoints[id];
        const wPct = Math.min(100, (pt.floor / 1.4) * 100).toFixed(1);
        const isFlag = !pt.pass;
        return `
          <button class="mob-plot-row ${isFlag ? 'is-flag' : ''}" type="button" data-mob-point="${esc(id)}" aria-pressed="${id === activeHeroId}">
            <span class="mob-plot-name">${esc(HERO_SHORT_NAMES[id] || pt.title)}</span>
            <span class="mob-bar-track" aria-hidden="true">
              <span class="mob-bar-limit" style="left:${limitPct}%"></span>
              <span class="mob-bar-fill ${isFlag ? 'is-flag' : ''}" style="width:${wPct}%"></span>
            </span>
            <span style="text-align:right;color:${isFlag ? C.flag : C.pass};font-weight:600;">${fmt(pt.floor)}</span>
          </button>`;
      }).join('');

    heroMobileChart.querySelectorAll('[data-mob-point]').forEach((btn) => {
      btn.addEventListener('click', () => selectHeroPoint(btn.dataset.mobPoint));
    });

    selectHeroPoint(activeHeroId);
  }

  function selectHeroPoint(id) {
    const pt = plotPoints[id];
    if (!pt) return;
    activeHeroId = id;
    if (id !== urlSample) {
      urlSample = id;
      updateUrl({ sample: id === 'ai_baseline' ? null : id }, 'finding');
    }

    const line = document.getElementById('heroDatumLine');
    const ring = document.getElementById('heroDatumRing');

    if (heroPlotBay) {
      heroPlotBay.dataset.state = pt.pass ? 'pass' : 'flag';
    }
    if (line) {
      line.style.transform = `translateX(${pt.x.toFixed(1)}px)`;
    }
    if (ring) {
      ring.style.transform = `translate(${pt.x.toFixed(1)}px, ${pt.y.toFixed(1)}px)`;
    }

    heroChartHost.querySelectorAll('.plot-hit').forEach((el) => {
      el.setAttribute('tabindex', el.dataset.pointId === id ? '0' : '-1');
    });

    roFloorSr.textContent = fmt(pt.floor);
    roFloor.className = pt.pass ? 'is-pass' : 'is-flag';
    roFace.textContent = pt.face === 'ref' ? 'phone clip' : pt.face;
    roStatus.textContent = pt.pass ? 'Within the phone range' : 'Grainier than both phones';
    roStatus.className = 'grain-status ' + (pt.pass ? 'is-pass' : 'is-flag');
    if (grainTagSample) grainTagSample.innerHTML = `<span class="grain-tag-name">${esc(HERO_SHORT_NAMES[id] || pt.title)}</span> <b class="${pt.pass ? 'is-pass' : 'is-flag'}">${fmt(pt.floor)}</b>`;
    if (heroStoryText) {
      const overPct = Math.max(1, Math.round(((pt.floor - LIMIT) / LIMIT) * 100));
      heroStoryText.textContent = HERO_STORY_COPY[id] || (
        pt.pass
          ? `${pt.title} stayed in range at ${fmt(pt.floor)}, with face sharpness at ${pt.face} of the untouched clip.`
          : `${pt.title} measured ${fmt(pt.floor)}, ${overPct}% above the 0.76 Android clip.`
      );
    }
    setGrainTarget(pt.floor);

    heroPresetStrip.querySelectorAll('.preset-pill').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.preset === id));
    });
    heroMobileChart.querySelectorAll('[data-mob-point]').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.mobPoint === id));
    });
  }

  heroPresetStrip.querySelectorAll('.preset-pill').forEach((btn) => {
    btn.addEventListener('click', () => selectHeroPoint(btn.dataset.preset));
  });

  /* Grain swatch: flat grey drawn with the measured noise floor, scaled up so it is visible.
     Left half is the Android clip (0.76, the top of the phone range); right half is the selected sample. */
  const GRAIN_SCALE = 12;
  const GRAIN_REF = PHONE_MAP.android.noise_floor;
  let grainShown = PHONE_MAP.ai_baseline.noise_floor;
  let grainTarget = grainShown;
  let grainRaf = null;

  function gauss(x, y, seed) {
    // Sum of three uniform hashes: cheap, deterministic, roughly Gaussian (unit variance after scaling)
    return (hash2d(x, y, seed) + hash2d(x, y, seed + 7) + hash2d(x, y, seed + 13) - 1.5) * 2;
  }

  function drawGrain(sampleFloor) {
    if (!grainCanvas) return;
    const rect = grainCanvas.getBoundingClientRect();
    const cssW = Math.max(1, Math.round(rect.width));
    const cssH = Math.max(1, Math.round(rect.height));
    if (grainCanvas.width !== cssW || grainCanvas.height !== cssH) {
      grainCanvas.width = cssW;
      grainCanvas.height = cssH;
    }
    const ctx = grainCanvas.getContext('2d');
    const img = ctx.createImageData(cssW, cssH);
    const half = Math.round(cssW / 2);
    const sdRef = GRAIN_REF * GRAIN_SCALE;
    const sdSample = sampleFloor * GRAIN_SCALE;
    const d = img.data;
    for (let y = 0; y < cssH; y++) {
      const base = 104 - (y / cssH) * 22;
      for (let x = 0; x < cssW; x++) {
        const sd = x < half ? sdRef : sdSample;
        const v = Math.max(0, Math.min(255, base + gauss(x, y, 5) * sd));
        const i = (y * cssW + x) * 4;
        d[i] = v;
        d[i + 1] = v;
        d[i + 2] = v + 2;
        d[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  /* The swatch, the readout number and the tag under the swatch move as one.
     The visible digits are aria-hidden; screen readers get the final value
     from the .sr-only twin, so the live region is not read frame by frame. */
  function paintGrainNums(v) {
    const txt = fmt(v);
    // The color follows the shown value, so it flips as the count crosses the phone max.
    const cls = v <= LIMIT ? 'is-pass' : 'is-flag';
    if (roFloorNum) roFloorNum.textContent = txt;
    if (roFloor) roFloor.className = cls;
    const tagNum = grainTagSample && grainTagSample.querySelector('b');
    if (tagNum) {
      tagNum.textContent = txt;
      tagNum.className = cls;
    }
  }

  function setGrainTarget(floor) {
    grainTarget = floor;
    if (grainRaf) cancelAnimationFrame(grainRaf);
    grainRaf = null;
    if (!grainCanvas || reducedMotion.matches || grainShown === grainTarget) {
      grainShown = grainTarget;
      if (grainCanvas) drawGrain(grainShown);
      paintGrainNums(grainShown);
      return;
    }
    const from = grainShown;
    const dur = 420;
    let start = null;
    paintGrainNums(from);
    // Time from the first rAF timestamp so the tween never mixes clocks, and clamp t.
    const step = (now) => {
      if (start === null) start = now;
      const t = Math.max(0, Math.min(1, (now - start) / dur));
      const e = 1 - Math.pow(1 - t, 4);
      grainShown = t < 1 ? from + (grainTarget - from) * e : grainTarget;
      drawGrain(grainShown);
      paintGrainNums(grainShown);
      grainRaf = t < 1 ? requestAnimationFrame(step) : null;
    };
    grainRaf = requestAnimationFrame(step);
  }

  if (grainCanvas && 'ResizeObserver' in window) {
    new ResizeObserver(() => drawGrain(grainShown)).observe(grainCanvas);
  }

  buildHeroChart();

  /* ============================================================
     4. 5-TELL VIEWFINDER PROBE + 1:1 CANVAS LOUPE
     ============================================================ */
  const [fx0, fx1, fy0, fy1] = DATA.boxes.face;
  const [hx0, hx1, hy0, hy1] = DATA.boxes.hair;

  const MEASURED_DEAD_FLAT = {
    0: { val: PHONE_MAP.iphone.dead_flat_pct, measured: true },
    69: { val: PHONE_MAP.ai_baseline.dead_flat_pct, measured: true },
    76: { val: PHONE_MAP.android.dead_flat_pct, measured: true },
    127: { val: DATA.presets.find((r) => r.label === 'camsim-c-balanced').dead, measured: true },
  };

  const TELLS_CONFIG = [
    {
      id: 'fps',
      frameNo: '01A',
      key: 'fps',
      tell: 'Choppy motion',
      threshold: 'flag below 23.5 fps',
      title: 'Choppy motion',
      flagRule: 'Flags below 23.5 fps',
      geom: 'Stream header cadence vs 24–60 fps smartphone norm',
      canvasCaption: 'Motion steps per second, this clip vs a 30 fps phone',
      desc: 'Read from the video file itself. SCAIL-2 and other Wan-based models render at 16 fps by default, while phones record 24 to 60 fps. A low frame rate is often the first thing people notice once the clip moves.',
      sliderLabel: 'Frame rate',
      min: 12, max: 60, initial: 16,
      presets: [
        { label: 'Wan/SCAIL 16 fps', val: 16 },
        { label: 'Cinema 24 fps', val: 24 },
        { label: 'Phone 30 fps', val: 30 },
        { label: 'Phone 60 fps', val: 60 },
      ],
      cmd: 'recast tells clip.mp4',
    },
    {
      id: 'hf',
      frameNo: '02A',
      key: 'hf%',
      tell: 'Soft detail',
      threshold: 'flag below 3.0% edges',
      title: 'Soft, upscaled detail',
      flagRule: 'Flags below 3.0% edges',
      geom: 'Whole-frame 2D luma spectrum (> half-Nyquist fine detail)',
      canvasCaption: 'Frequency spectrum, fine detail on the outer ring',
      desc: 'Measures how much of the whole frame is fine edge detail (the upper half of spatial frequencies). Soft decoding or heavy upscaling drops that share below 3%.',
      sliderLabel: 'Share of fine edge detail',
      min: 10, max: 760, initial: 88,
      presets: [
        { label: 'Soft upscale 1.8%', val: 18 },
        { label: 'Flag floor 3.0%', val: 30 },
        { label: 'Clean phone 8.8%', val: 88 },
        { label: 'Overgrained 75.2%', val: 752 },
      ],
      cmd: 'recast tells clip.mp4',
    },
    {
      id: 'skin',
      frameNo: '03A',
      key: 'skin',
      tell: 'Waxy skin',
      threshold: 'flag below 0.0060',
      title: 'Waxy skin',
      flagRule: 'Flags below 0.0060',
      geom: `Default box: --face ${DATA.boxes.face.join(',')} (x0,x1,y0,y1)`,
      canvasCaption: 'Skin patch texture profile',
      desc: `Measures fine texture on skin-colored pixels inside the face box (--face ${DATA.boxes.face.join(',')}). Below 0.0060, skin reads as waxy, over-smoothed or denoised too hard.`,
      sliderLabel: 'Skin texture',
      min: 20, max: 320, initial: 177,
      presets: [
        { label: 'Waxy AI 0.0038', val: 38 },
        { label: 'Limit 0.0060', val: 60 },
        { label: 'Phone 0.0177', val: 177 },
        { label: 'Overgrained 0.0300', val: 300 },
      ],
      cmd: `recast tells clip.mp4 --face ${DATA.boxes.face.join(',')}`,
    },
    {
      id: 'hair',
      frameNo: '04A',
      key: 'hair',
      tell: 'Shimmering hair',
      threshold: 'flag above 1.15',
      title: 'Shimmering hair',
      flagRule: 'Flags above 1.15',
      geom: `Default box: --hair ${DATA.boxes.hair.join(',')} (x0,x1,y0,y1)`,
      canvasCaption: 'Hair strands, one frame vs the next',
      desc: `Compares fine detail inside the hair box (--hair ${DATA.boxes.hair.join(',')}) from one frame to the next. Above 1.15, strands flicker or change shape between frames.`,
      sliderLabel: 'Hair shimmer',
      min: 20, max: 180, initial: 98,
      presets: [
        { label: 'Clean phone 0.33', val: 33 },
        { label: 'Sample AI 0.98', val: 98 },
        { label: 'Flag limit 1.15', val: 115 },
        { label: 'Severe boil 1.58', val: 158 },
      ],
      cmd: `recast tells clip.mp4 --hair ${DATA.boxes.hair.join(',')}`,
    },
    {
      id: 'floor',
      frameNo: '05A',
      key: 'floor',
      tell: 'Too much grain',
      threshold: 'flag above 0.76',
      title: 'Too much grain',
      flagRule: 'Flags above 0.76',
      geom: '5 native center crops (up to 640×640, 8×8 blocks, no scaling)',
      canvasCaption: '8×8 blocks at full size, flattest 20% outlined',
      desc: 'Finds the flattest parts of the picture (walls, sky, shadows) in five full-resolution crops and measures the noise left in them. Our two phone clips measured 0.00 and 0.76; added grain pushes the number higher.',
      sliderLabel: 'Grain level (noise floor)',
      min: 0, max: 140, initial: 69,
      presets: [
        { label: 'iPhone 0.00', val: 0 },
        { label: 'Untouched AI 0.69', val: 69 },
        { label: 'Android max 0.76', val: 76 },
        { label: 'CamSim 1.27', val: 127 },
      ],
      cmd: 'recast tells clip.mp4 --reference-band my_phone.json',
    },
  ];

  const frameStripEl = document.getElementById('frameStrip');
  const loupeName = document.getElementById('loupeName');
  const loupeFlag = document.getElementById('loupeFlag');
  const loupeGeom = document.getElementById('loupeGeom');
  const loupeDesc = document.getElementById('loupeDesc');
  const loupeCanvasCaption = document.getElementById('loupeCanvasCaption');
  const loupeCanvas = document.getElementById('loupeCanvas');
  const loupeMetricReadout = document.getElementById('loupeMetricReadout');
  const loupeVerdictBadge = document.getElementById('loupeVerdictBadge');
  const loupeSliderLabel = document.getElementById('loupeSliderLabel');
  const loupeSliderVal = document.getElementById('loupeSliderVal');
  const loupeSlider = document.getElementById('loupeSlider');
  const loupePresets = document.getElementById('loupePresets');
  const loupeActionTip = document.getElementById('loupeActionTip');
  const loupeCmd = document.getElementById('loupeCmd');
  const loupeCopyBtn = document.getElementById('loupeCopyBtn');
  const loupeCopyLabel = document.getElementById('loupeCopyLabel');

  let activeTellId = 'floor';
  if (TELLS_CONFIG.some((t) => t.id === pageQuery.get('clue'))) activeTellId = pageQuery.get('clue');
  let urlClue = activeTellId;
  let currentLoupeCmdRaw = '';
  const tellValues = Object.fromEntries(TELLS_CONFIG.map((t) => [t.id, t.initial]));
  let loupeVisible = true;
  let rafId = null;
  let lastHairPhase = -1;

  function drawFrameGraphic(t) {
    // Pure geometric viewfinder diagrams (zero microscopic SVG coordinate labels)
    const guides = `
      <line x1="30" y1="0" x2="30" y2="160" stroke="${C.lineSubtle}" stroke-width="0.75"/>
      <line x1="60" y1="0" x2="60" y2="160" stroke="${C.lineSubtle}" stroke-width="0.75"/>
      <line x1="0" y1="53.3" x2="90" y2="53.3" stroke="${C.lineSubtle}" stroke-width="0.75"/>
      <line x1="0" y1="106.6" x2="90" y2="106.6" stroke="${C.lineSubtle}" stroke-width="0.75"/>
      <path d="M41 80h8M45 76v8" stroke="${C.lineMid}" stroke-width="0.9"/>
    `;
    let overlay = '';
    if (t.id === 'fps') {
      overlay = `
        <rect x="20" y="28" width="58" height="102" rx="3" fill="none" stroke="${C.textMuted}" stroke-opacity="0.4" stroke-width="1" stroke-dasharray="3 2"/>
        <rect x="14" y="21" width="58" height="102" rx="3" fill="none" stroke="${C.textSecondary}" stroke-opacity="0.65" stroke-width="1"/>
        <rect x="8" y="14" width="58" height="102" rx="3" fill="${C.textPrimary}" fill-opacity="0.08" stroke="${C.textPrimary}" stroke-width="1.35"/>
        <line x1="12" y1="142" x2="78" y2="142" stroke="${C.flag}" stroke-width="1.3"/>
        <rect x="12" y="139" width="6" height="6" rx="1.5" fill="${C.flag}"/>
        <rect x="33" y="139" width="6" height="6" rx="1.5" fill="${C.flag}"/>
        <rect x="54" y="139" width="6" height="6" rx="1.5" fill="${C.flag}"/>
        <rect x="72" y="139" width="6" height="6" rx="1.5" fill="${C.textMuted}" fill-opacity="0.45"/>
      `;
    } else if (t.id === 'hf') {
      overlay = `
        <rect x="7" y="7" width="76" height="146" rx="3" fill="${C.textPrimary}" fill-opacity="0.06" stroke="${C.textPrimary}" stroke-opacity="0.82" stroke-width="1.3"/>
        <path d="M14 124 L25 90 L33 106 L45 46 L55 92 L65 64 L76 124" fill="none" stroke="${C.pass}" stroke-width="1.7" stroke-linejoin="round"/>
        <line x1="12" y1="124" x2="78" y2="124" stroke="${C.lineMid}" stroke-width="1"/>
        <line x1="45" y1="22" x2="45" y2="124" stroke="${C.textSecondary}" stroke-opacity="0.55" stroke-width="1" stroke-dasharray="2 3"/>
      `;
    } else if (t.id === 'skin') {
      const rx = (fx0 * 90).toFixed(1);
      const ry = (fy0 * 160).toFixed(1);
      const rw = ((fx1 - fx0) * 90).toFixed(1);
      const rh = ((fy1 - fy0) * 160).toFixed(1);
      overlay = `
        <rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="3" fill="${C.flag}" fill-opacity="0.16" stroke="${C.flag}" stroke-width="1.4"/>
        <path d="M${rx} ${Number(ry) + 9}V${ry}h9M${Number(rx) + Number(rw) - 9} ${ry}h9v9M${rx} ${Number(ry) + Number(rh) - 9}v9h9M${Number(rx) + Number(rw) - 9} ${Number(ry) + Number(rh)}h9v-9" fill="none" stroke="${C.textPrimary}" stroke-width="1.35"/>
      `;
    } else if (t.id === 'hair') {
      const rx = (hx0 * 90).toFixed(1);
      const ry = (hy0 * 160).toFixed(1);
      const rw = ((hx1 - hx0) * 90).toFixed(1);
      const rh = ((hy1 - hy0) * 160).toFixed(1);
      overlay = `
        <rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="3" fill="${C.warn}" fill-opacity="0.16" stroke="${C.warn}" stroke-width="1.4"/>
        <path d="M18 19 Q31 11 45 19 T72 19 M18 28 Q31 20 45 28 T72 28 M18 36 Q31 29 45 36 T72 36" fill="none" stroke="${C.textPrimary}" stroke-width="1.15"/>
      `;
    } else {
      const side = 58;
      const sx0 = (90 - side) / 2;
      const sy0 = (160 - side) / 2;
      const cell = side / 8;
      let grid = '';
      const flatCells = [[0,0],[0,1],[0,2],[1,0],[1,1],[7,0],[7,1],[7,2],[6,0],[6,1],[2,0],[7,3]];
      flatCells.forEach(([c, r]) => {
        grid += `<rect x="${(sx0 + c * cell).toFixed(1)}" y="${(sy0 + r * cell).toFixed(1)}" width="${cell.toFixed(1)}" height="${cell.toFixed(1)}" fill="${C.pass}" fill-opacity="0.45"/>`;
      });
      for (let k = 1; k < 8; k++) {
        grid += `<line x1="${(sx0 + k * cell).toFixed(1)}" y1="${sy0}" x2="${(sx0 + k * cell).toFixed(1)}" y2="${sy0 + side}" stroke="${C.lineMid}" stroke-width="0.55"/>`;
        grid += `<line x1="${sx0}" y1="${(sy0 + k * cell).toFixed(1)}" x2="${sx0 + side}" y2="${(sy0 + k * cell).toFixed(1)}" stroke="${C.lineMid}" stroke-width="0.55"/>`;
      }
      overlay = `
        ${grid}
        <rect x="${sx0}" y="${sy0}" width="${side}" height="${side}" rx="2" fill="${C.textPrimary}" fill-opacity="0.05" stroke="${C.textPrimary}" stroke-opacity="0.85" stroke-width="1.35"/>
      `;
    }
    return `<svg viewBox="0 0 90 160" aria-hidden="true">${guides}${overlay}</svg>`;
  }

  function isTellFlagged(id, v) {
    if (id === 'floor') return v / 100 > LIMIT;
    if (id === 'fps') return v < 23.5;
    if (id === 'skin') return v / 10000 < 0.006;
    if (id === 'hair') return v / 100 > 1.15;
    if (id === 'hf') return v / 10 < 3.0;
    return false;
  }

  function initFrameStrip() {
    frameStripEl.innerHTML = TELLS_CONFIG.map((t) => `
      <button class="frame-card" type="button" data-tell="${t.id}" tabindex="${t.id === activeTellId ? '0' : '-1'}" aria-pressed="${t.id === activeTellId}" data-verdict="${isTellFlagged(t.id, tellValues[t.id]) ? 'flag' : 'pass'}">
        <div class="frame-sprocket-row">
          <span>${t.frameNo}</span>
          <span class="frame-state-lbl">${t.id === activeTellId ? '<span class="frame-state-dot" aria-hidden="true"></span>LOUPE' : '9:16'}</span>
        </div>
        <div class="frame-viewport">${drawFrameGraphic(t)}</div>
        <div class="frame-tell">${esc(t.tell)}</div>
        <div class="frame-key">${esc(t.key)}</div>
        <div class="frame-threshold">${esc(t.threshold)}</div>
      </button>`
    ).join('');

    const cards = Array.from(frameStripEl.querySelectorAll('.frame-card'));
    cards.forEach((btn, idx) => {
      btn.addEventListener('click', () => {
        if (btn.dataset.tell === activeTellId) return;
        activeTellId = btn.dataset.tell;
        updateFrameStripState();
        syncLoupeControls();
      });
      btn.addEventListener('keydown', (e) => {
        let next = -1;
        if (e.key === 'ArrowRight') next = (idx + 1) % cards.length;
        else if (e.key === 'ArrowLeft') next = (idx - 1 + cards.length) % cards.length;
        else if (e.key === 'Home') next = 0;
        else if (e.key === 'End') next = cards.length - 1;
        if (next !== -1) {
          e.preventDefault();
          activeTellId = cards[next].dataset.tell;
          updateFrameStripState();
          syncLoupeControls();
          cards[next].focus();
        }
      });
    });
  }

  function updateFrameStripState() {
    if (activeTellId !== urlClue) {
      urlClue = activeTellId;
      updateUrl({ clue: activeTellId === 'floor' ? null : activeTellId }, 'checker');
    }
    frameStripEl.querySelectorAll('.frame-card').forEach((btn) => {
      const id = btn.dataset.tell;
      const active = id === activeTellId;
      const flagged = isTellFlagged(id, tellValues[id]);
      btn.setAttribute('aria-pressed', String(active));
      btn.setAttribute('tabindex', active ? '0' : '-1');
      btn.dataset.verdict = flagged ? 'flag' : 'pass';
      const lbl = btn.querySelector('.frame-state-lbl');
      if (lbl) lbl.innerHTML = active ? '<span class="frame-state-dot" aria-hidden="true"></span>LOUPE' : '9:16';
    });
  }

  function syncLoupeControls() {
    const cfg = TELLS_CONFIG.find((t) => t.id === activeTellId);
    loupeName.innerHTML = `${esc(cfg.title)} <span class="loupe-key">${esc(cfg.key)}</span>`;
    loupeFlag.textContent = cfg.flagRule;
    loupeGeom.textContent = cfg.geom;
    loupeDesc.textContent = cfg.desc;
    loupeCanvasCaption.textContent = cfg.canvasCaption;
    loupeSliderLabel.textContent = cfg.sliderLabel;
    loupeSlider.min = cfg.min;
    loupeSlider.max = cfg.max;
    loupeSlider.value = tellValues[cfg.id];
    currentLoupeCmdRaw = cfg.cmd;
    loupeCmd.innerHTML = `<span class="install-prompt">$ </span>${esc(cfg.cmd)}`;

    loupePresets.innerHTML = cfg.presets.map((p) =>
      `<button class="preset-pill" type="button" data-lval="${p.val}" aria-pressed="${tellValues[cfg.id] === p.val}">${esc(p.label)}</button>`
    ).join('');

    loupePresets.querySelectorAll('.preset-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        const val = Number(btn.dataset.lval);
        tellValues[cfg.id] = val;
        loupeSlider.value = val;
        lastHairPhase = -1;
        syncPresetHighlight();
        drawLoupe(performance.now());
      });
    });

    lastHairPhase = -1;
    updateLoupeReadout();
    drawLoupe(performance.now());
    manageLoop();
  }

  loupeCopyBtn.addEventListener('click', () => {
    copyText(currentLoupeCmdRaw, loupeCopyBtn, loupeCopyLabel, loupeCmd);
  });

  function syncPresetHighlight() {
    const cur = tellValues[activeTellId];
    loupePresets.querySelectorAll('.preset-pill').forEach((b) => {
      b.setAttribute('aria-pressed', String(Number(b.dataset.lval) === cur));
    });
    updateLoupeReadout();
    updateFrameStripState();
  }

  loupeSlider.addEventListener('input', () => {
    tellValues[activeTellId] = Number(loupeSlider.value);
    lastHairPhase = -1;
    syncPresetHighlight();
    drawLoupe(performance.now());
  });

  function setLoupeTip(flagged, msg) {
    if (!loupeActionTip) return;
    loupeActionTip.className = 'loupe-action-tip ' + (flagged ? 'is-flag' : '');
    loupeActionTip.innerHTML = `<strong>${flagged ? 'What to fix:' : 'Looking good:'}</strong> ${esc(msg)}`;
  }

  function updateLoupeReadout() {
    const v = tellValues[activeTellId];
    if (activeTellId === 'floor') {
      const fl = v / 100;
      const exact = MEASURED_DEAD_FLAT[v];
      const deadText = exact
        ? `${fmt(exact.val, exact.val < 0.1 ? 2 : 1)}% perfectly flat (measured)`
        : `about ${fmt(Math.max(0.02, 2.2 * Math.exp(-3.4 * Math.max(0, fl - 0.65))), 1)}% perfectly flat (simulated)`;
      loupeSliderVal.textContent = fmt(fl);
      loupeMetricReadout.textContent = `grain ${fmt(fl)} · ${deadText}`;
      const flagged = fl > LIMIT;
      loupeVerdictBadge.textContent = flagged ? 'TOO GRAINY' : 'IN PHONE RANGE';
      loupeVerdictBadge.className = flagged ? 'cli-flag' : 'cli-pass';
      loupeSlider.setAttribute('aria-valuetext', `${fmt(fl)} grain, ${flagged ? 'too grainy' : 'in phone range'}`);
      setLoupeTip(flagged, flagged
        ? 'Skip the grain preset, or turn it down until flat areas measure 0.76 or less.'
        : 'Flat areas already sit inside the phone range (0.00 to 0.76). This clip does not need more grain.'
      );
    } else if (activeTellId === 'fps') {
      loupeSliderVal.textContent = `${v} fps`;
      loupeMetricReadout.textContent = `${v} fps vs 30 fps phone`;
      const flagged = v < 23.5;
      loupeVerdictBadge.textContent = flagged ? 'CHOPPY MOTION' : 'PHONE FRAME RATE';
      loupeVerdictBadge.className = flagged ? 'cli-flag' : 'cli-pass';
      loupeSlider.setAttribute('aria-valuetext', `${v} frames per second, ${flagged ? 'choppy motion' : 'phone frame rate'}`);
      setLoupeTip(flagged, flagged
        ? 'Render at 24 to 30 fps if the model allows it, or interpolate with GIMM-VFI. FFmpeg minterpolate warped fingers and hair in fast motion in our tests.'
        : 'Inside the 24 to 60 fps that phones record.'
      );
    } else if (activeTellId === 'skin') {
      const sk = v / 10000;
      loupeSliderVal.textContent = sk.toFixed(4);
      loupeMetricReadout.textContent = `skin ${sk.toFixed(4)} (limit >= 0.0060)`;
      const flagged = sk < 0.006;
      loupeVerdictBadge.textContent = flagged ? 'WAXY SKIN' : 'SKIN TEXTURE OK';
      loupeVerdictBadge.className = flagged ? 'cli-flag' : 'cli-pass';
      loupeSlider.setAttribute('aria-valuetext', `${sk.toFixed(4)} skin texture, ${flagged ? 'waxy skin' : 'skin texture ok'}`);
      setLoupeTip(flagged, flagged
        ? 'Turn the denoiser down (hqdn3d 4 made the face 29% softer in our test) and check the face at full size with recast compare --layout face.'
        : 'Skin keeps its fine texture, above the 0.0060 line.'
      );
    } else if (activeTellId === 'hair') {
      const hb = v / 100;
      loupeSliderVal.textContent = fmt(hb);
      loupeMetricReadout.textContent = `hair boil ${fmt(hb)} (limit <= 1.15)`;
      const flagged = hb > 1.15;
      loupeVerdictBadge.textContent = flagged ? 'SHIMMERING HAIR' : 'STEADY HAIR';
      loupeVerdictBadge.className = flagged ? 'cli-flag' : 'cli-pass';
      loupeSlider.setAttribute('aria-valuetext', `${fmt(hb)} hair shimmer, ${flagged ? 'shimmering hair' : 'steady hair'}`);
      setLoupeTip(flagged, flagged
        ? 'Strands flicker from frame to frame. Check them at full size with recast compare --layout hair, and make sure the LoRA .diff layers loaded.'
        : 'Hair holds its shape from frame to frame, at or below 1.15.'
      );
    } else if (activeTellId === 'hf') {
      const hf = v / 10;
      loupeSliderVal.textContent = `${fmt(hf, 1)}%`;
      loupeMetricReadout.textContent = `hf% ${fmt(hf, 1)}% (limit >= 3.0%)`;
      const flagged = hf < 3.0;
      loupeVerdictBadge.textContent = flagged ? 'SOFT DETAIL' : 'DETAIL OK';
      loupeVerdictBadge.className = flagged ? 'cli-flag' : 'cli-pass';
      loupeSlider.setAttribute('aria-valuetext', `${fmt(hf, 1)} percent fine edge detail, ${flagged ? 'soft detail' : 'detail ok'}`);
      setLoupeTip(flagged, flagged
        ? 'Look for a soft upscale or a second compression pass that wiped fine edges below 3.0%.'
        : 'The frame keeps fine edge detail above 3.0%.'
      );
    }
  }

  function hash2d(x, y, seed = 1) {
    let n = Math.imul(x + 37, 374761393) + Math.imul(y + 17, 668265263) + Math.imul(seed, 1442695041);
    n = (n ^ (n >>> 13)) * 1274126177;
    return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
  }

  const LOUPE_LOGICAL_W = 420;
  const LOUPE_LOGICAL_H = 210;

  function drawLoupe(ts) {
    const ctx = loupeCanvas.getContext('2d');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(LOUPE_LOGICAL_W * dpr);
    const targetH = Math.round(LOUPE_LOGICAL_H * dpr);
    if (loupeCanvas.width !== targetW || loupeCanvas.height !== targetH) {
      loupeCanvas.width = targetW;
      loupeCanvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = LOUPE_LOGICAL_W;
    const H = LOUPE_LOGICAL_H;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.well;
    ctx.fillRect(0, 0, W, H);

    const v = tellValues[activeTellId];

    if (activeTellId === 'floor') {
      const fl = v / 100;
      const flagged = fl > LIMIT;
      const cols = 10;
      const rows = 5;
      const cell = 38;
      const ox = Math.floor((W - cols * cell) / 2);
      const oy = Math.floor((H - rows * cell) / 2);

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const isFlatRegion = (c < 2) || (c === 9 && r < 2);
          const baseLuma = isFlatRegion ? 42 + r * 3 : 58 + ((c * 19 + r * 29) % 86);
          const bx = ox + c * cell;
          const by = oy + r * cell;
          const sub = cell / 4;
          for (let sy = 0; sy < 4; sy++) {
            for (let sx = 0; sx < 4; sx++) {
              const rnd = hash2d(c * 4 + sx, r * 4 + sy, 7) - 0.5;
              const naturalDetail = isFlatRegion ? 0 : rnd * 34;
              const addedNoise = rnd * fl * 46;
              const lum = Math.max(12, Math.min(238, Math.round(baseLuma + naturalDetail + addedNoise)));
              ctx.fillStyle = `rgb(${lum},${lum},${lum})`;
              ctx.fillRect(bx + sx * sub, by + sy * sub, sub, sub);
            }
          }
          ctx.strokeStyle = isFlatRegion ? (flagged ? C.flag : C.pass) : 'rgba(255,255,255,0.12)';
          ctx.lineWidth = isFlatRegion ? 1.5 : 0.75;
          ctx.strokeRect(bx + 0.5, by + 0.5, cell - 1, cell - 1);
        }
      }
    } else if (activeTellId === 'fps') {
      const tSec = reducedMotion.matches ? 1.25 : (ts / 1000) % 2.5;
      const lanes = [
        { label: `YOUR CLIP (${v} fps)`, fps: v, y: 36, col: v < 23.5 ? C.flag : C.pass },
        { label: 'REAL PHONE (30 fps)', fps: 30, y: 122, col: C.textPrimary },
      ];
      lanes.forEach((lane) => {
        ctx.font = '600 12px "JetBrains Mono", monospace';
        ctx.fillStyle = lane.col;
        ctx.fillText(lane.label, 16, lane.y - 10);

        ctx.fillStyle = C.surface;
        ctx.fillRect(16, lane.y, W - 32, 44);
        ctx.strokeStyle = 'rgba(255,255,255,0.10)';
        ctx.strokeRect(16.5, lane.y + 0.5, W - 33, 43);

        const stepCount = Math.min(30, Math.round(lane.fps));
        for (let i = 0; i <= stepCount; i++) {
          const tx = 16 + (i / stepCount) * (W - 32);
          ctx.fillStyle = C.overlap;
          ctx.fillRect(tx, lane.y + 36, 1, 8);
        }

        const qT = Math.floor(tSec * lane.fps) / lane.fps;
        const norm = (qT / 2.5) % 1;
        const px = 26 + norm * (W - 72);

        for (let g = 3; g >= 1; g--) {
          const gNorm = (((qT - g / lane.fps) / 2.5) + 1) % 1;
          const gx = 26 + gNorm * (W - 72);
          ctx.fillStyle = lane.col;
          ctx.globalAlpha = 0.14 * (4 - g);
          ctx.fillRect(gx, lane.y + 8, 16, 24);
        }
        ctx.globalAlpha = 1;
        ctx.fillStyle = lane.col;
        ctx.fillRect(px, lane.y + 8, 16, 24);
      });
    } else if (activeTellId === 'skin') {
      const sk = v / 10000;
      const flagged = sk < 0.006;
      const ox = 16;
      const oy = 18;
      const sw = 164;
      const sh = 164;
      for (let y = 0; y < sh; y += 4) {
        for (let x = 0; x < sw; x += 4) {
          const pore = (hash2d(x, y, 13) - 0.5) * (sk * 1600);
          const r = Math.min(245, Math.max(90, Math.round(186 + pore)));
          const g = Math.min(220, Math.max(70, Math.round(145 + pore * 0.88)));
          const b = Math.min(200, Math.max(60, Math.round(121 + pore * 0.8)));
          ctx.fillStyle = `rgb(${r},${g},${b})`;
          ctx.fillRect(ox + x, oy + y, 4, 4);
        }
      }
      ctx.strokeStyle = flagged ? C.flag : C.pass;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(ox + 0.5, oy + 0.5, sw - 1, sh - 1);

      const gx = ox + sw + 18;
      const gw = W - gx - 16;
      ctx.fillStyle = C.surface;
      ctx.fillRect(gx, oy, gw, sh);
      ctx.strokeStyle = 'rgba(255,255,255,0.10)';
      ctx.strokeRect(gx + 0.5, oy + 0.5, gw - 1, sh - 1);

      const mid = oy + sh / 2;
      const threshH = 15;
      ctx.fillStyle = 'rgba(255, 98, 89, 0.14)';
      ctx.fillRect(gx + 1, mid - threshH, gw - 2, threshH * 2);

      ctx.beginPath();
      for (let i = 0; i < gw - 12; i += 3) {
        const amp = (hash2d(i, 4, 21) - 0.5) * Math.min(sh - 16, sk * 3200);
        const y = mid + amp;
        if (i === 0) ctx.moveTo(gx + 6 + i, y);
        else ctx.lineTo(gx + 6 + i, y);
      }
      ctx.strokeStyle = flagged ? C.flag : C.pass;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.font = '500 12px "JetBrains Mono", monospace';
      ctx.fillStyle = C.textMuted;
      ctx.fillText('0.0060 waxy floor', gx + 8, oy + sh - 10);
    } else if (activeTellId === 'hair') {
      const hb = v / 100;
      const flagged = hb > 1.15;
      const phase = reducedMotion.matches ? 1 : Math.floor(ts / 120);
      lastHairPhase = phase;

      const topY = 14;
      const boxH = 180;
      ctx.fillStyle = C.surface;
      ctx.fillRect(16, topY, W - 32, boxH);
      ctx.strokeStyle = flagged ? C.flag : 'rgba(255,255,255,0.10)';
      ctx.strokeRect(16.5, topY + 0.5, W - 33, boxH - 1);

      for (let s = 0; s < 18; s++) {
        const baseY = topY + 14 + s * 8.2;
        ctx.beginPath();
        for (let x = 26; x <= W - 26; x += 12) {
          const jitter = (hash2d(x, s, phase) - 0.5) * Math.max(0, hb - 0.25) * 9.5;
          const wave = Math.sin(x * 0.03 + s * 0.4) * 3.5;
          const py = baseY + wave + jitter;
          if (x === 26) ctx.moveTo(x, py);
          else ctx.lineTo(x, py);
        }
        ctx.strokeStyle = s % 3 === 0 ? (flagged ? C.flag : C.textPrimary) : C.textMuted;
        ctx.lineWidth = s % 3 === 0 ? 1.4 : 0.85;
        ctx.stroke();
      }
      ctx.font = '500 12px "JetBrains Mono", monospace';
      ctx.fillStyle = flagged ? C.flag : C.pass;
      ctx.fillText(flagged ? 'TEMPORAL BOIL DETECTED (> 1.15)' : 'COHERENT ACROSS FRAMES (<= 1.15)', 26, topY + boxH - 12);
    } else if (activeTellId === 'hf') {
      const hf = v / 10;
      const flagged = hf < 3.0;

      const bars = 24;
      const bx0 = 16;
      const bw = (W - 32) / bars;
      const baseY = 176;
      const halfIdx = 12;

      ctx.fillStyle = flagged ? 'rgba(255, 98, 89, 0.10)' : 'rgba(52, 211, 153, 0.08)';
      ctx.fillRect(bx0 + halfIdx * bw, 16, (bars - halfIdx) * bw, baseY - 16);

      for (let i = 0; i < bars; i++) {
        const isHigh = i >= halfIdx;
        const lowH = 126 * Math.exp(-i * 0.14);
        const highScale = Math.min(1.0, hf / 45);
        const barH = isHigh
          ? Math.max(4, (14 + highScale * 116) * Math.exp(-(i - halfIdx) * 0.09))
          : lowH;
        ctx.fillStyle = isHigh ? (flagged ? C.flag : C.pass) : C.overlap;
        ctx.fillRect(bx0 + i * bw + 2, baseY - barH, bw - 5, barH);
      }

      ctx.strokeStyle = C.textPrimary;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(bx0 + halfIdx * bw, 14);
      ctx.lineTo(bx0 + halfIdx * bw, baseY);
      ctx.stroke();

      ctx.font = '500 12px "JetBrains Mono", monospace';
      ctx.fillStyle = C.textSecondary;
      ctx.fillText('LOW FREQ', bx0 + 4, 196);
      ctx.fillStyle = flagged ? C.flag : C.pass;
      ctx.fillText('HALF-NYQUIST +', bx0 + halfIdx * bw + 6, 196);
    }
  }

  function loopTick(ts) {
    if (!loupeVisible || document.hidden || reducedMotion.matches) {
      rafId = null;
      return;
    }
    if (activeTellId === 'fps') {
      drawLoupe(ts);
      rafId = requestAnimationFrame(loopTick);
    } else if (activeTellId === 'hair') {
      const phase = Math.floor(ts / 120);
      if (phase !== lastHairPhase) drawLoupe(ts);
      rafId = requestAnimationFrame(loopTick);
    } else {
      rafId = null;
    }
  }

  function manageLoop() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (!reducedMotion.matches && loupeVisible && (activeTellId === 'fps' || activeTellId === 'hair')) {
      rafId = requestAnimationFrame(loopTick);
    }
  }

  if ('IntersectionObserver' in window) {
    const obs = new IntersectionObserver((entries) => {
      loupeVisible = entries[0].isIntersecting;
      manageLoop();
    }, { threshold: 0.05 });
    obs.observe(loupeCanvas);
  }
  document.addEventListener('visibilitychange', manageLoop);
  reducedMotion.addEventListener('change', () => {
    lastHairPhase = -1;
    manageLoop();
    drawLoupe(performance.now());
  });

  initFrameStrip();
  syncLoupeControls();

  /* ============================================================
     5. CLI EVIDENCE TABS (DESKTOP TABLE + MOBILE CARDS)
     ============================================================ */
  const cliTabList = document.getElementById('cliTabList');
  const cliPanel = document.getElementById('cliPanel');
  const cliOutputEl = document.getElementById('cliOutput');
  const cliMobileCardsEl = document.getElementById('cliMobileCards');
  const cliReadEl = document.getElementById('cliRead');

  const CLI_VIEWS = {
    // The "tells" view is written in index.html so it reads without JavaScript.
    tells: {
      pre: cliOutputEl.innerHTML,
      read: cliReadEl ? cliReadEl.textContent : '',
      cards: cliMobileCardsEl.innerHTML,
    },
    eval: {
      pre: `<span class="cli-dim">$ recast eval --src ai_baseline.mp4 --cand pn-primary.mp4 --json out.json</span>
metric        baseline  hqdn3d 4  note
--------------------------------------------------------------------
SSIM             1.000     0.900  structural fidelity drops
Oklab ΔE          0.00      2.17  perceptual color drift
face sharp       1.00×     <span class="cli-flag">0.71×</span>  <span class="cli-flag">29% face detail erased</span>
noise floor       0.69      <span class="cli-pass">0.41</span>  phone band via skin blur`,
      read: 'The denoiser brought grain down to 0.41, inside the phone range, but face sharpness fell to 0.71× of the original. That fix costs 29% of the face detail.',
      cards: `
        <div class="cli-mob-card">
          <div class="cli-mob-top"><strong>recast eval: pn-primary (hqdn3d 4)</strong><span class="cli-flag">face 0.71× (-29%)</span></div>
          <div class="cli-mob-meta">SSIM 0.900 · Oklab ΔE 2.17 · floor <span class="cli-pass">0.41</span> (down from 0.69)</div>
        </div>`,
    },
    compare: {
      pre: `<span class="cli-dim">$ recast compare --files raw.mp4 out.mp4 --labels raw out --layout face --out crop.mp4</span>
<span class="cli-pass">Wrote crop.mp4</span> (synced 1:1 crop of --face 0.22,0.78,0.06,0.42 + audio)
<span class="cli-dim">Use --layout hair for strand shimmer, or --layout grid for 2×2.</span>`,
      read: 'This one prints no score. It writes a side-by-side video cropped to the face, so you can judge skin and grain by eye at full size.',
      cards: `
        <div class="cli-mob-card">
          <div class="cli-mob-top"><strong>recast compare --layout face</strong><span class="cli-pass">Wrote crop.mp4</span></div>
          <div class="cli-mob-meta">Synced 1:1 crop of --face 0.22,0.78,0.06,0.42 with source audio</div>
        </div>`,
    },
  };

  function setCliTab(id) {
    const view = CLI_VIEWS[id] || CLI_VIEWS.tells;
    cliOutputEl.innerHTML = view.pre;
    cliMobileCardsEl.innerHTML = view.cards;
    if (cliReadEl) cliReadEl.textContent = view.read || '';
    cliPanel.setAttribute('aria-labelledby', `cli-tab-${id}`);
    cliTabList.querySelectorAll('[data-cli]').forEach((b) => {
      b.setAttribute('aria-selected', String(b.dataset.cli === id));
    });
  }
  cliTabList.querySelectorAll('[data-cli]').forEach((btn) => {
    btn.addEventListener('click', () => setCliTab(btn.dataset.cli));
  });
  bindTablistKeys(cliTabList);
  setCliTab('tells');

  /* On phones the sample output folds behind a row that still shows both
     results. Wider screens have no row to open it, so they always show it,
     and turning a phone to a wider layout reopens it. */
  const cliEvidence = document.getElementById('cliEvidence');
  const phoneQuery = window.matchMedia('(max-width: 640px)');
  if (cliEvidence) {
    if (phoneQuery.matches) cliEvidence.open = false;
    const reopenWhenWide = (e) => { if (!e.matches) cliEvidence.open = true; };
    if (phoneQuery.addEventListener) phoneQuery.addEventListener('change', reopenWhenWide);
    else if (phoneQuery.addListener) phoneQuery.addListener(reopenWhenWide);
  }

  /* ============================================================
     6. BENCHMARK EXPLORER TABLE (PRIMARY METRICS UP FRONT)
     ============================================================ */
  const benchTabList = document.getElementById('benchTabList');
  const benchHost = document.getElementById('benchTableHost');
  const benchSortGroup = document.getElementById('benchSortGroup');
  const benchSort = document.getElementById('benchSort');
  let activeBenchTab = 'presets';
  let activeBenchSort = 'floor';

  function repoNameFor(label) {
    if (label.startsWith('pn-')) return 'Phone Native';
    if (label.startsWith('cfr-')) return 'Camera Forensic';
    if (label.startsWith('camsim-')) return 'CamSim v2';
    return 'Combined arm';
  }

  const benchStatus = document.getElementById('benchStatus');
  function announceBench() {
    if (!benchStatus) return;
    const tab = benchTabList.querySelector('[aria-selected="true"]');
    const sort = benchSortGroup.querySelector('[aria-pressed="true"]');
    const parts = [tab ? tab.textContent.trim() : ''];
    if (activeBenchTab !== 'phones' && sort) parts.push(`sorted by ${sort.textContent.trim().toLowerCase()}`);
    benchStatus.textContent = `Showing ${parts.filter(Boolean).join(', ')}`;
  }

  /* On phones the table shows the first rows as cards; the rest sit behind "Show all". */
  const BENCH_PREVIEW_ROWS = 5;
  const benchMoreBtn = document.getElementById('benchMoreBtn');
  let benchExpanded = false;
  function syncBenchMore(total) {
    if (!benchMoreBtn) return;
    const collapsible = total > BENCH_PREVIEW_ROWS;
    benchMoreBtn.hidden = !collapsible;
    benchHost.classList.toggle('is-expanded', benchExpanded || !collapsible);
    benchMoreBtn.setAttribute('aria-expanded', String(benchExpanded));
    const what = activeBenchTab === 'presets' ? `${total} presets` : `${total} runs`;
    benchMoreBtn.textContent = benchExpanded ? `Show the first ${BENCH_PREVIEW_ROWS}` : `Show all ${what}`;
  }
  if (benchMoreBtn) {
    benchMoreBtn.addEventListener('click', () => {
      benchExpanded = !benchExpanded;
      syncBenchMore(benchHost.querySelectorAll('tbody tr').length);
      if (!benchExpanded) benchMoreBtn.scrollIntoView({ block: 'nearest' });
    });
  }

  function renderBenchTable() {
    // The phone clips have nothing to sort, so the whole "Sort by" control hides.
    benchSort.style.display = activeBenchTab === 'phones' ? 'none' : '';
    benchHost.setAttribute('aria-labelledby', `bench-tab-${activeBenchTab}`);

    if (activeBenchTab === 'phones') {
      const rows = DATA.phoneBand.map((r) => {
        const isAi = r.role === 'ai';
        return `
          <tr class="${isAi ? 'is-winner' : ''}">
            <td class="c-name"><strong>${esc(r.file)}</strong></td>
            <td class="num-col" data-label="Grain"><strong style="color:var(--text-primary);">${fmt(r.noise_floor)}</strong></td>
            <td class="c-verdict"><span class="status-tag status-pass">${isAi ? 'Already in range' : 'Phone reference'}</span></td>
            <td data-label="Role"><code>${esc(r.role)}</code></td>
            <td class="num-col" data-label="Resolution">${r.width}×${r.height}</td>
            <td class="num-col" data-label="Flat blocks">${fmt(r.dead_flat_pct)}%</td>
            <td class="num-col" data-label="Block SD">${fmt(r.median_block_sd)}</td>
          </tr>`;
      }).join('');
      benchHost.innerHTML = `
        <table class="data-table bench-cards">
          <thead>
            <tr>
              <th>Sample clip</th>
              <th class="num-col">Grain</th>
              <th>Note</th>
              <th>Role</th>
              <th class="num-col">Resolution</th>
              <th class="num-col">Perfectly flat blocks</th>
              <th class="num-col">Median block SD</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>`;
      syncBenchMore(0);
      return;
    }

    const srcRows = activeBenchTab === 'presets' ? [...DATA.presets] : [...DATA.fullScorecard];
    srcRows.sort((a, b) => {
      if (activeBenchSort === 'floor') return a.floor - b.floor;
      if (activeBenchSort === 'face') return Math.abs(a.face - 1) - Math.abs(b.face - 1);
      return b.ssim - a.ssim;
    });

    const maxScale = activeBenchTab === 'presets' ? 1.4 : 1.6;
    const limitPct = (LIMIT / maxScale) * 100;

    const rowsHtml = srcRows.map((r, idx) => {
      const inBand = r.floor <= LIMIT;
      const damagedFace = r.face < 0.8;
      const isWinner = r.label === 'pn-a-encode' || r.label === 'camsim-control';
      const overScale = r.floor > maxScale;
      const barPct = Math.min(100, (r.floor / maxScale) * 100);
      const overPct = Math.max(1, Math.round(((r.floor - LIMIT) / LIMIT) * 100));
      let badge = '';
      if (damagedFace) {
        badge = `<span class="status-tag status-flag">DETAIL LOSS (${Math.round((1 - r.face) * 100)}%)</span>`;
      } else if (inBand) {
        badge = '<span class="status-tag status-pass">IN RANGE</span>';
      } else {
        badge = `<span class="status-tag status-flag">+${overPct}% OVER</span>`;
      }

      return `
        <tr class="${isWinner ? 'is-winner' : damagedFace ? 'is-damage' : ''}${idx >= BENCH_PREVIEW_ROWS ? ' is-extra' : ''}">
          <td class="c-name"><span class="cand-name">${esc(r.label)}</span><span class="cand-tool">${esc(repoNameFor(r.label))}</span></td>
          <td class="c-wide">
            <div class="floor-meter">
              <div class="floor-track" aria-hidden="true">
                <div class="floor-limit" style="left:${limitPct.toFixed(1)}%"></div>
                <div class="floor-fill ${inBand ? 'is-pass' : 'is-flag'}" style="width:${barPct.toFixed(1)}%"></div>
              </div>
              <span class="mono floor-num">${fmt(r.floor)}${overScale ? `<span class="floor-overflow" title="Exceeds ${maxScale} chart scale">+</span>` : ''}</span>
            </div>
          </td>
          <td class="c-verdict">${badge}</td>
          <td class="num-col" data-label="Face">${fmt(r.face)}×</td>
          <td class="num-col" data-label="SSIM">${fmt(r.ssim, 3)}</td>
          <td class="num-col" data-label="Color ΔE">${fmt(r.de)}</td>
          <td class="c-tool">${esc(repoNameFor(r.label))}</td>
          <td class="num-col" data-label="kbps">${Math.round(r.kbps).toLocaleString()}</td>
        </tr>`;
    }).join('');

    benchHost.innerHTML = `
      <table class="data-table bench-cards">
        <thead>
          <tr>
            <th>Preset</th>
            <th>Grain (phone max 0.76)</th>
            <th>Verdict</th>
            <th class="num-col">Face sharpness</th>
            <th class="num-col"><abbr title="Structural Similarity Index (higher is closer to source)">SSIM</abbr></th>
            <th class="num-col"><abbr title="Oklab perceptual color shift (lower is closer to source)">Color ΔE</abbr></th>
            <th>Tool</th>
            <th class="num-col">kbps</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>`;
    syncBenchMore(srcRows.length);
  }

  /* The table's view is restored from the URL before the tablist binds its roving
     tabindex (see updateUrl). */
  const BENCH_TABS = ['presets', 'full', 'phones'];
  const BENCH_SORTS = ['floor', 'face', 'ssim'];
  if (BENCH_TABS.includes(pageQuery.get('table'))) activeBenchTab = pageQuery.get('table');
  if (BENCH_SORTS.includes(pageQuery.get('sort'))) activeBenchSort = pageQuery.get('sort');
  benchTabList.querySelectorAll('[data-bench-tab]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.benchTab === activeBenchTab)));
  benchSortGroup.querySelectorAll('[data-sort]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.sort === activeBenchSort)));

  function syncBenchUrl() {
    updateUrl({
      table: activeBenchTab === 'presets' ? null : activeBenchTab,
      sort: activeBenchSort === 'floor' ? null : activeBenchSort,
    }, 'benchmarks');
  }

  benchTabList.querySelectorAll('[data-bench-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeBenchTab = btn.dataset.benchTab;
      benchTabList.querySelectorAll('[data-bench-tab]').forEach((b) => b.setAttribute('aria-selected', String(b === btn)));
      renderBenchTable();
      announceBench();
      syncBenchUrl();
    });
  });
  bindTablistKeys(benchTabList);

  benchSortGroup.querySelectorAll('[data-sort]').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeBenchSort = btn.dataset.sort;
      benchSortGroup.querySelectorAll('[data-sort]').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      renderBenchTable();
      announceBench();
      syncBenchUrl();
    });
  });

  renderBenchTable();

  /* ============================================================
     7. LAB A: COLAB DISCONNECT & SHA-256 RESUME (IN-PLACE DOM)
     ============================================================ */
  const resumeStripEl = document.getElementById('resumeStrip');
  const resumeLogEl = document.getElementById('resumeLog');
  const resumePhaseLabel = document.getElementById('resumePhaseLabel');
  const resumeSavedBadge = document.getElementById('resumeSavedBadge');
  const resumeProgressFill = document.getElementById('resumeProgressFill');
  const btnResumeStart = document.getElementById('btnResumeStart');
  const btnResumeDrop = document.getElementById('btnResumeDrop');
  const btnResumeContinue = document.getElementById('btnResumeContinue');
  const btnResumeAuto = document.getElementById('btnResumeAuto');
  const btnResumeReset = document.getElementById('btnResumeReset');

  const HASHES = ['8f3a91c4', '4c91b7e2', 'e207d4a8', '91d3f05c', '3a72c8b1', '6f18e94d'];
  const STATE_LABELS = {
    pending: 'Queued',
    rendering: 'Rendering…',
    saved: 'Saved to Drive',
    skipped: 'Checked · skipped',
    lost: 'Lost in disconnect',
  };

  let resumeTimers = [];
  let simPhase = 'idle';
  // True while "Play full demo" drives the steps; its button then reads "Stop the demo".
  let autoDemo = false;
  let winStates = ['pending', 'pending', 'pending', 'pending', 'pending', 'pending'];

  function clearResumeTimers() {
    resumeTimers.forEach((t) => clearTimeout(t));
    resumeTimers = [];
  }

  function setAutoDemo(on) {
    autoDemo = on;
    if (btnResumeAuto) btnResumeAuto.classList.toggle('is-on', on);
  }

  function initResumeStrip() {
    resumeStripEl.innerHTML = HASHES.map((_, idx) => `
      <div class="win-cell is-pending" data-win="${idx}">
        <svg class="hatch-bg" viewBox="0 0 120 120" preserveAspectRatio="none" aria-hidden="true" style="display:none;">
          <defs>
            <pattern id="lostCellHatch${idx}" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0.5" y1="0" x2="0.5" y2="8" stroke="${C.flag}" stroke-opacity="0.30" stroke-width="1.4"/>
            </pattern>
          </defs>
          <rect width="120" height="120" fill="url(#lostCellHatch${idx})"/>
        </svg>
        <div class="win-id"><span>Window ${idx + 1}</span><span class="win-icon"></span></div>
        <div class="win-state"></div>
        <div class="win-hash"></div>
      </div>`
    ).join('');
  }

  function syncResumeButtons() {
    const activeBefore = document.activeElement;
    const isResumeFocus = activeBefore === btnResumeStart || activeBefore === btnResumeDrop || activeBefore === btnResumeContinue;

    btnResumeStart.disabled = (simPhase === 'running1' || simPhase === 'resuming');
    btnResumeDrop.disabled = !(simPhase === 'committed3');
    btnResumeContinue.disabled = !(simPhase === 'dropped');
    if (btnResumeAuto) btnResumeAuto.disabled = !autoDemo && (simPhase === 'running1' || simPhase === 'resuming');

    [btnResumeStart, btnResumeDrop, btnResumeContinue].forEach((b) => {
      b.classList.remove('btn-platinum', 'btn-glass', 'btn-danger-outline');
      b.classList.add('btn-glass');
    });
    let nextFocusTarget = btnResumeReset;
    if (simPhase === 'idle' || simPhase === 'complete') {
      btnResumeStart.classList.replace('btn-glass', 'btn-platinum');
      nextFocusTarget = btnResumeStart;
    } else if (simPhase === 'committed3') {
      btnResumeDrop.classList.replace('btn-glass', 'btn-danger-outline');
      nextFocusTarget = btnResumeDrop;
    } else if (simPhase === 'dropped') {
      btnResumeContinue.classList.replace('btn-glass', 'btn-platinum');
      nextFocusTarget = btnResumeContinue;
    }

    // Preserve keyboard focus when the clicked step button becomes disabled
    if (isResumeFocus && activeBefore && activeBefore.disabled && nextFocusTarget && !nextFocusTarget.disabled) {
      nextFocusTarget.focus();
    }
  }

  function updateResumeDOM(phaseText, logText) {
    if (phaseText) resumePhaseLabel.textContent = phaseText;
    if (logText) resumeLogEl.innerHTML = logText;

    const cells = resumeStripEl.querySelectorAll('.win-cell');
    winStates.forEach((st, idx) => {
      const cell = cells[idx];
      if (!cell) return;
      cell.className = `win-cell is-${st}`;
      const hatch = cell.querySelector('.hatch-bg');
      if (hatch) hatch.style.display = st === 'lost' ? 'block' : 'none';

      const committed = st === 'saved' || st === 'skipped';
      const iconEl = cell.querySelector('.win-icon');
      if (iconEl) {
        iconEl.innerHTML = st === 'skipped'
          ? `<svg class="icon icon-sm" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5L6.5 12 13 4.5" stroke="${C.pass}"/></svg>`
          : st === 'lost'
            ? `<svg class="icon icon-sm" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" stroke="${C.flag}"/></svg>`
            : '';
      }
      cell.querySelector('.win-state').textContent = STATE_LABELS[st];
      cell.querySelector('.win-hash').textContent = committed
        ? `sha256:${HASHES[idx]}`
        : st === 'lost'
          ? 'renders again'
          : st === 'rendering'
            ? 'saves when done'
            : idx === 0 ? 'renders first' : `waits for window ${idx}`;
    });
    const savedCount = winStates.filter((s) => s === 'saved' || s === 'skipped').length;
    const skippedCount = winStates.filter((s) => s === 'skipped').length;
    const hasLost = winStates.includes('lost');
    if (resumeProgressFill) {
      resumeProgressFill.style.transform = `scaleX(${(savedCount / HASHES.length).toFixed(4)})`;
      resumeProgressFill.className = 'resume-progress-fill' + (
        savedCount === HASHES.length ? ' is-pass' : hasLost ? ' is-flag' : ''
      );
    }
    if (resumeSavedBadge) {
      if (savedCount === HASHES.length && skippedCount > 0) {
        resumeSavedBadge.textContent = `All 6 on Drive · ${skippedCount} skipped, none redone`;
        resumeSavedBadge.className = 'resume-saved-badge is-pass';
      } else if (hasLost) {
        resumeSavedBadge.textContent = `${savedCount} of 6 windows safe on Drive · 1 lost`;
        resumeSavedBadge.className = 'resume-saved-badge is-flag';
      } else {
        resumeSavedBadge.textContent = `${savedCount} of 6 windows saved to Drive`;
        resumeSavedBadge.className = 'resume-saved-badge' + (savedCount > 0 ? ' is-pass' : '');
      }
    }
    syncResumeButtons();
  }

  /* The end state of each animated step. Reduced motion jumps straight to it,
     and so does stopping the full demo partway through a step. */
  function settleFirstThreeSaved() {
    simPhase = 'committed3';
    winStates = ['saved', 'saved', 'saved', 'pending', 'pending', 'pending'];
    updateResumeDOM(
      'Windows 1 to 3 saved. Next: disconnect Colab (step 2).',
      '<span class="cli-pass">Saved windows 1 to 3</span> to Google Drive with checksums. Click <strong>2. Disconnect Colab</strong> next.'
    );
  }

  function settleRecovered() {
    simPhase = 'complete';
    winStates = ['skipped', 'skipped', 'skipped', 'saved', 'saved', 'saved'];
    updateResumeDOM(
      'All 6 windows done. Waiting for a person to approve.',
      '<span class="cli-pass">Checked and skipped windows 1 to 3, rendered windows 4 to 6.</span> The result waits as candidate.mp4 until a person approves it.'
    );
  }

  function startRender() {
    clearResumeTimers();
    if (reducedMotion.matches) {
      settleFirstThreeSaved();
      return;
    }
    simPhase = 'running1';
    winStates = ['pending', 'pending', 'pending', 'pending', 'pending', 'pending'];
    updateResumeDOM('Rendering from window 1', 'Rendering on the A100. Each window is saved to Drive the moment it finishes…');
    const stepMs = 300;
    [0, 1, 2].forEach((i) => {
      resumeTimers.push(setTimeout(() => {
        winStates[i] = 'rendering';
        updateResumeDOM(`Rendering window ${i + 1}`, `Rendering window ${i + 1} (85 frames)…`);
      }, i * stepMs * 2));
      resumeTimers.push(setTimeout(() => {
        winStates[i] = 'saved';
        if (i === 2) simPhase = 'committed3';
        updateResumeDOM(
          i === 2 ? 'Windows 1 to 3 saved. Next: disconnect Colab (step 2).' : i === 0 ? 'Window 1 saved' : `Windows 1 to ${i + 1} saved`,
          `<span class="cli-pass">Saved window ${i + 1}</span> to Drive · sha256:${HASHES[i]}`
        );
      }, i * stepMs * 2 + stepMs));
    });
  }

  function dropColab() {
    if (simPhase !== 'committed3') return;
    clearResumeTimers();
    simPhase = 'dropped';
    winStates = ['saved', 'saved', 'saved', 'lost', 'pending', 'pending'];
    updateResumeDOM(
      'Colab disconnected during window 4. One window lost.',
      '<span class="cli-flag">Disconnected in window 4.</span> Only the unfinished window 4 is lost. Windows 1 to 3 are already on Drive with their checksums.'
    );
  }

  function continueRender() {
    if (simPhase !== 'dropped') return;
    clearResumeTimers();
    if (reducedMotion.matches) {
      settleRecovered();
      return;
    }
    simPhase = 'resuming';
    const stepMs = 280;
    updateResumeDOM('Checking saved windows…', 'Same command, run again. Checking windows 1 to 3 against their saved checksums…');

    [0, 1, 2].forEach((i) => {
      resumeTimers.push(setTimeout(() => {
        winStates[i] = 'skipped';
        updateResumeDOM(i === 0 ? 'Checked window 1' : `Checked windows 1 to ${i + 1}`, `<span class="cli-pass">sha256:${HASHES[i]} matches.</span> Skipped window ${i + 1}; no GPU time spent on it again.`);
      }, (i + 1) * stepMs));
    });

    [3, 4, 5].forEach((i, offset) => {
      resumeTimers.push(setTimeout(() => {
        winStates[i] = 'rendering';
        updateResumeDOM(`Resuming at window ${i + 1}`, `Rendering window ${i + 1}, continuing from the last frames of window ${i}…`);
      }, 3 * stepMs + offset * stepMs * 2 + 120));

      resumeTimers.push(setTimeout(() => {
        winStates[i] = 'saved';
        const done = i === 5;
        if (done) {
          simPhase = 'complete';
          setAutoDemo(false);
        }
        updateResumeDOM(
          done ? 'All 6 windows done. Waiting for a person to approve.' : `Saved window ${i + 1}`,
          done
            ? '<span class="cli-pass">All 6 windows done.</span> The result waits as candidate.mp4 until a person approves it.'
            : `<span class="cli-pass">Saved window ${i + 1}</span> to Drive · sha256:${HASHES[i]}`
        );
      }, 3 * stepMs + offset * stepMs * 2 + stepMs + 120));
    });
  }

  function playAutoDemo() {
    clearResumeTimers();
    if (reducedMotion.matches) {
      simPhase = 'complete';
      winStates = ['skipped', 'skipped', 'skipped', 'saved', 'saved', 'saved'];
      updateResumeDOM(
        'Done: 3 windows skipped, 3 rendered, no GPU work repeated',
        '<span class="cli-pass">Recovered.</span> Windows 1 to 3 were checked and skipped; windows 4 to 6 rendered. The result waits as candidate.mp4 for approval.'
      );
      return;
    }
    setAutoDemo(true);
    startRender();
    // Each step clears pending timers, so schedule the next step after the current one runs.
    resumeTimers.push(setTimeout(() => {
      if (simPhase !== 'committed3') return;
      dropColab();
      resumeTimers.push(setTimeout(() => {
        if (simPhase === 'dropped') continueRender();
      }, 1000));
    }, 2150));
  }

  /* Stopping halts the motion at once: a step in progress jumps to its end,
     and the numbered buttons take over from there. */
  function stopAutoDemo() {
    clearResumeTimers();
    setAutoDemo(false);
    if (simPhase === 'running1') settleFirstThreeSaved();
    else if (simPhase === 'resuming') settleRecovered();
    else syncResumeButtons();
  }

  // A step the person presses takes over from the full demo.
  btnResumeStart.addEventListener('click', () => {
    setAutoDemo(false);
    startRender();
  });
  btnResumeDrop.addEventListener('click', () => {
    setAutoDemo(false);
    dropColab();
  });
  btnResumeContinue.addEventListener('click', () => {
    setAutoDemo(false);
    continueRender();
  });
  if (btnResumeAuto) {
    btnResumeAuto.addEventListener('click', () => {
      if (autoDemo) stopAutoDemo();
      else playAutoDemo();
    });
  }

  btnResumeReset.addEventListener('click', () => {
    clearResumeTimers();
    setAutoDemo(false);
    simPhase = 'idle';
    winStates = ['pending', 'pending', 'pending', 'pending', 'pending', 'pending'];
    updateResumeDOM('Ready · 6 windows of 85 frames', 'Click <strong>1. Start the render</strong>, then disconnect Colab and run the same command again.');
  });

  initResumeStrip();
  updateResumeDOM(
    'Ready · 6 windows of 85 frames',
    'Click <strong>1. Start the render</strong>, then disconnect Colab and run the same command again. Or press <strong>Play full demo</strong>.'
  );

  /* Links that promise a recovery ("Watch a disconnect recovery") play it once they land. */
  document.addEventListener('click', (e) => {
    const link = e.target.closest('[data-play-resume]');
    if (!link || !btnResumeAuto) return;
    if (autoDemo || (simPhase !== 'idle' && simPhase !== 'complete')) return;
    // Tracked with the demo's own timers, so Reset or a step pressed before it fires cancels it.
    resumeTimers.push(setTimeout(playAutoDemo, reducedMotion.matches ? 0 : 700));
  });

  /* ============================================================
     8. LAB B: ADAPTIVE WINDOW FILMSTRIP PLANNER
     ============================================================ */
  const frameSlider = document.getElementById('frameSlider');
  const frameValEl = document.getElementById('frameVal');
  const secValEl = document.getElementById('secVal');
  const pmFixedWin = document.getElementById('pmFixedWin');
  const pmFixedTail = document.getElementById('pmFixedTail');
  const pmAdaptPick = document.getElementById('pmAdaptPick');
  const pmAdaptTail = document.getElementById('pmAdaptTail');
  const fixedTrackStat = document.getElementById('fixedTrackStat');
  const adaptTrackStat = document.getElementById('adaptTrackStat');
  const fixedFilmstrip = document.getElementById('fixedFilmstrip');
  const adaptFilmstrip = document.getElementById('adaptFilmstrip');
  const framePresetBtns = document.querySelectorAll('[data-frames]');

  function planWindows(n, segLen, overlap = 5) {
    const step = segLen - overlap;
    const count = n <= segLen ? 1 : 1 + Math.ceil((n - segLen) / step);
    const padded = segLen + (count - 1) * step;
    const padFrames = padded - n;
    const segments = [];
    for (let i = 0; i < count; i++) {
      const start = i * step;
      const end = start + segLen;
      const ov = i === 0 ? 0 : overlap;
      const realStart = start + ov;
      const realCount = Math.max(0, Math.min(n, end) - realStart);
      const padCount = Math.max(0, end - Math.max(n, realStart));
      segments.push({ index: i + 1, segLen, ov, realCount, padCount });
    }
    return { segLen, count, padded, padFrames, segments };
  }

  function bestAdaptive(n) {
    let best = null;
    for (const seg of [81, 85, 89]) {
      const plan = planWindows(n, seg, 5);
      if (!best || plan.count < best.count || (plan.count === best.count && plan.padFrames < best.padFrames)) {
        best = plan;
      }
    }
    return best;
  }

  function renderFilmstripBars(host, plan) {
    const uid = host.id;
    host.innerHTML = plan.segments.map((seg) => {
      const ovPct = (seg.ov / seg.segLen) * 100;
      const realPct = (seg.realCount / seg.segLen) * 100;
      const padPct = (seg.padCount / seg.segLen) * 100;
      const severe = seg.padCount > 40;
      const labelRight = severe && seg.realCount <= 8;
      const hatchCol = severe ? C.flag : C.textMuted;
      const patId = `padH_${uid}_${seg.index}`;
      const padSvg = `<svg viewBox="0 0 400 44" preserveAspectRatio="xMinYMid slice" aria-hidden="true"><defs><pattern id="${patId}" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0.5" y1="0" x2="0.5" y2="8" stroke="${hatchCol}" stroke-width="1.8"/></pattern></defs><rect width="400" height="44" fill="url(#${patId})"/></svg>`;
      return `
        <div class="fstrip-win" style="flex:${seg.segLen} 1 0;" title="Window ${seg.index}: ${seg.ov} overlap, ${seg.realCount} real and ${seg.padCount} frozen frames">
          ${seg.ov ? `<div class="fstrip-overlap" style="width:${ovPct.toFixed(2)}%"></div>` : ''}
          ${seg.realCount ? `<div class="fstrip-real" style="width:${realPct.toFixed(2)}%"></div>` : ''}
          ${seg.padCount ? `<div class="fstrip-pad ${severe ? '' : 'is-minor'}" style="width:${padPct.toFixed(2)}%">${padSvg}</div>` : ''}
          <span class="fstrip-win-label ${labelRight ? 'is-right' : ''}">${seg.realCount} real${seg.padCount ? ` + ${seg.padCount} frozen` : ''}</span>
        </div>`;
    }).join('');
  }

  function updatePlanner() {
    const n = Number(frameSlider.value);
    const secs = fmt(n / 16);
    frameValEl.textContent = n;
    secValEl.textContent = secs;

    framePresetBtns.forEach((b) => {
      b.setAttribute('aria-pressed', String(Number(b.dataset.frames) === n));
    });

    const fixed = planWindows(n, 81, 5);
    const adapt = bestAdaptive(n);
    const degenerate = fixed.padFrames > 40;
    const winWord = (c) => (c === 1 ? '1 window' : `${c} windows`);

    pmFixedWin.textContent = winWord(fixed.count);
    pmFixedWin.className = `pmetric-v ${degenerate ? 'is-flag' : ''}`;
    pmFixedTail.textContent = String(fixed.padFrames);
    pmFixedTail.className = `pmetric-v ${degenerate ? 'is-flag' : ''}`;
    pmAdaptPick.textContent = `${adapt.segLen} frames × ${adapt.count}`;
    pmAdaptTail.textContent = String(adapt.padFrames);

    frameSlider.setAttribute(
      'aria-valuetext',
      `${n} frames (${secs} seconds): fixed windows leave ${fixed.padFrames} frozen frames, adaptive leaves ${adapt.padFrames}`
    );

    fixedTrackStat.textContent = `${winWord(fixed.count)} · ${fixed.padFrames} frozen frames${degenerate ? ', ghost risk' : ''}`;
    fixedTrackStat.className = 'filmstrip-track-stat ' + (degenerate ? 'is-flag' : '');
    adaptTrackStat.textContent = `${winWord(adapt.count)} of ${adapt.segLen} frames · ${adapt.padFrames} frozen frames`;

    renderFilmstripBars(fixedFilmstrip, fixed);
    renderFilmstripBars(adaptFilmstrip, adapt);
  }

  frameSlider.addEventListener('input', updatePlanner);
  framePresetBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      frameSlider.value = btn.dataset.frames;
      updatePlanner();
    });
  });
  updatePlanner();

  /* ============================================================
     9. LAB C: ADAPTER DELTA COMPLETENESS + RENDER PROFILES
     ============================================================ */
  const adapterBarsEl = document.getElementById('adapterBars');
  const ADAPTER_INFO = [
    { key: 'i2v', title: 'LightX2V I2V step-distill', note: 'Pair-only loaders silently skip all 285 direct .diff tensors, softening hair detail.' },
    { key: 't2v', title: 'LightX2V T2V step-distill', note: 'Explicitly skips channel-mismatched patch_embedding.diff for SCAIL-2 multi-condition width.' },
    { key: 'relight', title: 'SCAIL-2 official relighting LoRA', note: '400 verified LoRA pairs fused alongside fast or hero stacks.' },
    { key: 'dpo', title: 'SCAIL-2 bias-aware DPO LoRA', note: '400 verified LoRA pairs; verified in full during geometry ablations.' },
  ];

  const maxTensors = 488 + 285;
  adapterBarsEl.innerHTML = `
    <div class="adapter-legend">
      <span class="legend-item"><span class="legend-swatch" style="background:var(--text-primary);"></span>Standard LoRA matrix pairs</span>
      <span class="legend-item"><span class="legend-swatch" style="background:var(--signal-delta);"></span>Direct .diff / .diff_b deltas preserved by RecastKit</span>
    </div>` +
    ADAPTER_INFO.map((item) => {
      const c = DATA.adapterCounts[item.key];
      const total = c.pairs + c.direct;
      const pPct = (c.pairs / maxTensors) * 100;
      const dPct = (c.direct / maxTensors) * 100;
      return `
        <div class="adapter-row" data-adapter="${item.key}">
          <div class="adapter-row-top">
            <span class="adapter-row-name">${esc(item.title)} (<code>${item.key}</code>)<span class="adapter-load-tag">In this profile</span></span>
            <span class="adapter-row-count">${c.pairs} LoRA pairs${c.direct ? ` + <span class="delta-highlight">${c.direct} direct .diff</span>` : ' + 0 direct'} = ${total}</span>
          </div>
          <div class="tensor-track" role="img" aria-label="${c.pairs} LoRA pairs and ${c.direct} direct diff tensors">
            <div class="tensor-pairs" style="width:${pPct.toFixed(1)}%"></div>
            ${c.direct ? `<div class="tensor-direct" style="width:${dPct.toFixed(1)}%"></div>` : ''}
          </div>
          <div class="adapter-row-note">${esc(item.note)}</div>
        </div>`;
    }).join('');

  const PROFILES_VIEW = [
    { id: 'fast', stack: ['t2v'], steps: '8', cfg: '1.0', shift: '1.0', fps: '16 fps', note: 'Quickest preview. Skips the one T2V layer that does not fit SCAIL-2 (patch_embedding.diff).' },
    { id: 'fast-relight', stack: ['t2v', 'relight'], steps: '8', cfg: '1.0', shift: '1.0', fps: '16 fps', note: 'Default in the Colab notebook. The fast stack plus the official relighting LoRA.' },
    { id: 'control16', stack: ['i2v'], steps: '8', cfg: '1.0', shift: '1.0', fps: '16 fps (89/5)', note: 'Loads the full I2V stack, all 488 pairs and 285 .diff layers.' },
    { id: 'hero-relight', stack: ['relight'], steps: '40', cfg: '4.0', shift: '5.0', fps: '16 fps', note: 'Slowest, for best quality. 40 steps instead of 8, without the speed-up LoRA.' },
  ];

  const profileTabsEl = document.getElementById('profileTabs');
  const profilePanelEl = document.getElementById('profilePanel');
  const profileKvEl = document.getElementById('profileKv');
  const profileCmdEl = document.getElementById('profileCmd');
  const profileCopyBtn = document.getElementById('profileCopyBtn');
  const profileCopyLabel = document.getElementById('profileCopyLabel');
  let activeProfileId = 'fast-relight';
  let currentProfileCmdRaw = '';

  function initProfileInspector() {
    profileTabsEl.innerHTML = PROFILES_VIEW.map((p) =>
      `<button class="preset-pill" type="button" role="tab" id="prof-tab-${p.id}" data-prof="${p.id}" aria-selected="${p.id === activeProfileId}" aria-controls="profilePanel">${esc(p.id)}</button>`
    ).join('');

    profileTabsEl.querySelectorAll('[data-prof]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (btn.dataset.prof === activeProfileId) return;
        activeProfileId = btn.dataset.prof;
        updateProfileView();
      });
    });
    profileCopyBtn.addEventListener('click', () => {
      copyText(currentProfileCmdRaw, profileCopyBtn, profileCopyLabel, profileCmdEl);
    });
    bindTablistKeys(profileTabsEl);
    updateProfileView();
  }

  function updateProfileView() {
    profileTabsEl.querySelectorAll('[data-prof]').forEach((btn) => {
      btn.setAttribute('aria-selected', String(btn.dataset.prof === activeProfileId));
    });
    profilePanelEl.setAttribute('aria-labelledby', `prof-tab-${activeProfileId}`);
    const p = PROFILES_VIEW.find((x) => x.id === activeProfileId);
    profileKvEl.innerHTML = `
      <tr><td>Profile</td><td>${esc(p.id)}</td></tr>
      <tr><td>Adapters loaded</td><td>${p.stack.map(esc).join(' + ')}</td></tr>
      <tr><td><abbr title="Sampling steps / Classifier-Free Guidance / Flow-matching shift">Steps / CFG / Shift</abbr></td><td>${p.steps} / ${p.cfg} / ${p.shift}</td></tr>
      <tr><td>Frame rate</td><td>${esc(p.fps)}</td></tr>
      <tr><td>Use it for</td><td style="font-family:var(--font-body);color:var(--text-secondary);">${esc(p.note)}</td></tr>
    `;
    adapterBarsEl.querySelectorAll('.adapter-row[data-adapter]').forEach((row) => {
      row.classList.toggle('is-on', p.stack.includes(row.dataset.adapter));
    });
    currentProfileCmdRaw = `recast modernize manifest --from manifest.json --profile ${p.id} --adaptive-windows --output run.json`;
    profileCmdEl.innerHTML = `<span class="install-prompt">$ </span>recast modernize manifest \\\n  --from manifest.json \\\n  --profile ${esc(p.id)} \\\n  --adaptive-windows \\\n  --output run.json`;
  }
  initProfileInspector();

  /* ============================================================
     10. 6-STAGE PIPELINE STEPPER (IN-PLACE TABS, ZERO FOCUS LOSS)
     ============================================================ */
  const STAGES = [
    {
      idx: 'STAGE 01',
      short: 'Inventory',
      title: 'Inventory and character profile',
      hw: 'CPU · Local',
      files: 'jobs.py · media.py · cli.py',
      why: 'Freezes exact source SHA-256 hashes, codec, fps, rotation, and audio offsets while deduplicating identical files into aliases so a clip is never rendered twice.',
      fixes: [
        'Zero hardcoded characters: supply any JSON modeled on examples/demo-character.json',
        'Path-traversal guard blocks archive or source paths escaping the working root',
        'Editing a prompt or reference image invalidates stale resume fingerprints automatically',
      ],
      ioIn: 'inputs/*.mp4 + character.json + refs/',
      ioOut: 'manifest.json (SHA-256 source fingerprints + alias map)',
    },
    {
      idx: 'STAGE 02',
      short: 'Prepare & Mask',
      title: 'Canvas normalize and subject masking',
      hw: 'GPU / Seeded',
      files: 'masks.py · track_v2.py · batch.py',
      why: 'Builds aligned render-canvas inputs (512×896 or 512×704), pose-matched RGBA reference cutouts, and verified subject masks without crashing between WAN and SAM.',
      fixes: [
        'Scoped native decord bridge prevents WAN torch-bridge .asnumpy() crashes inside SAM 3',
        'Supports explicit subject_seed PNG or full binary subject_mask for multi-person scenes',
        'Optional YuNet face_blur_model isolates source-identity leakage strictly to the tracked subject',
      ],
      ioIn: 'Normalized canvas + subject_seed or SAM 3 weights',
      ioOut: 'Aligned mask tensors + pose-matched reference inputs',
    },
    {
      idx: 'STAGE 03',
      short: '14B Engine',
      title: 'Zero-copy meta BF16 load and adapter fusion',
      hw: 'A100 80 GB',
      files: 'runtime.py · engine_v2.py',
      why: 'Constructs the 14B SCAIL-2 DiT on PyTorch meta in BF16 (assign=True), rebuilds RoPE frequencies, keeps T5 on CPU, and caches VAE/CLIP/T5 embeddings across windows.',
      fixes: [
        'Safely converts FSDP2 checkpoints to BF16 safetensors (987 to 1,307 tensors)',
        'Verifies all 488 LoRA pairs and 285 direct .diff tensors (never silently drops deltas)',
        'Explicitly skips channel-mismatched patch_embedding.diff on T2V adapters',
      ],
      ioIn: 'Pinned SCAIL-2 BF16 checkpoint + verified adapter stack',
      ioOut: 'Resident A100 80 GB DiT + ConditioningCache',
    },
    {
      idx: 'STAGE 04',
      short: 'Window Journal',
      title: 'Seekable adaptive windows and SHA-256 chain',
      hw: 'Resumable',
      files: 'pipeline_v2.py · queue_v2.py',
      why: 'Commits lossless RGB frames and the exact decoded overlap tail after every completed window, chained by SHA-256 to its predecessor on durable storage.',
      fixes: [
        'Colab disconnects cost at most one window; re-running the same command resumes at the next window',
        'Adaptive {81, 85, 89} window planner prevents 75-frame cloned tail double-exposure',
        'flock worker guard, CU budget limiter, and one automatic CUDA exit-75 restart',
      ],
      ioIn: 'Seekable sampler plan + prior window overlap tail',
      ioOut: 'Per-window lossless RGB + chained SHA-256 journal JSON',
    },
    {
      idx: 'STAGE 05',
      short: 'Linear Finish',
      title: 'Post-VRAM finishing and exact AAC restore',
      hw: 'Post-VRAM',
      files: 'finish_v2.py · scripts/modernization_models.py',
      why: 'Releases diffusion VRAM before running optional GIMM-VFI, MatAnyone 2, or RelayVSR adapters via explicit argv lists, then muxes back to exact source dimensions and audio timing.',
      fixes: [
        'Linear-light sRGB to linear compositing with occlusion, contact, and shadow mattes',
        'Exposed-actor safety rule refuses frames leaking original actor pixels without a clean plate',
        'Stream-copies or AAC-restores audio with verified source PTS duration alignment',
      ],
      ioIn: 'Assembled window RGB + optional neural adapters',
      ioOut: '<checkpoint>/candidates/<job_id>/candidate.mp4',
    },
    {
      idx: 'STAGE 06',
      short: 'Ruler & Release',
      title: 'CPU tells check and SHA-256 release gate',
      hw: 'CPU-only QA',
      files: 'realism/tells.py · realism/evaluate.py · qa_v2.py',
      why: 'Separates technical file integrity from human visual approval, scores the candidate on the 5 tells, and publishes only after an explicit SHA-256-matched review record.',
      fixes: [
        'Technical completion never auto-publishes without a human accept review JSON',
        'Refuses to overwrite existing released masters when content hashes differ',
        'Generates 1:1 synced face and hair inspection strips via recast compare',
      ],
      ioIn: 'candidate.mp4 + human review.json (SHA-256 matched)',
      ioOut: 'Verified final master + deduplicated alias exports',
    },
  ];

  const stageRailEl = document.getElementById('stageRail');
  const stagePanelEl = document.getElementById('stagePanel');
  let activeStage = 0;

  function initStages() {
    stageRailEl.innerHTML = STAGES.map((s, idx) => `
      <button class="stage-btn" type="button" role="tab" id="stage-tab-${idx}" aria-selected="${idx === activeStage}" aria-controls="stagePanel" data-stage="${idx}">
        <span class="stage-idx">${s.idx}</span>
        <span class="stage-name">${esc(s.short)}</span>
        <span class="stage-hw">${esc(s.hw)}</span>
      </button>`
    ).join('') + '<span class="stage-rail-indicator" aria-hidden="true"></span>';

    stageRailEl.querySelectorAll('.stage-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const next = Number(btn.dataset.stage);
        if (next === activeStage) return;
        activeStage = next;
        updateStageView();
      });
    });
    bindTablistKeys(stageRailEl);
    updateStageView();
  }

  function updateStageView() {
    stageRailEl.style.setProperty('--stage-idx', String(activeStage));
    stageRailEl.querySelectorAll('.stage-btn').forEach((btn) => {
      btn.setAttribute('aria-selected', String(Number(btn.dataset.stage) === activeStage));
    });
    const s = STAGES[activeStage];
    stagePanelEl.setAttribute('aria-labelledby', `stage-tab-${activeStage}`);
    stagePanelEl.innerHTML = `
      <div class="stage-panel-main">
        <div class="stage-panel-head">
          <h4 class="stage-panel-title">${esc(s.idx)}: ${esc(s.title)}</h4>
          <span class="stage-files">${esc(s.files)}</span>
        </div>
        <p class="stage-why">${esc(s.why)}</p>
        <ul class="stage-fixes">
          ${s.fixes.map((f) => `<li><span class="fix-bullet" aria-hidden="true"></span><span>${esc(f)}</span></li>`).join('')}
        </ul>
      </div>
      <div class="stage-io-box">
        <div>
          <div class="stage-io-label">Execution tier</div>
          <div class="stage-io-val">${esc(s.hw)}</div>
        </div>
        <div>
          <div class="stage-io-label">Inputs</div>
          <div class="stage-io-val">${esc(s.ioIn)}</div>
        </div>
        <div>
          <div class="stage-io-label">Verified output artifact</div>
          <div class="stage-io-val" style="color:var(--signal-pass);">${esc(s.ioOut)}</div>
        </div>
      </div>
    `;
  }
  initStages();

  /* ============================================================
     11. FILTERABLE COLLAPSIBLE CODE MAP
     ============================================================ */
  /* The 14 module rows are written in index.html so they read without JavaScript;
     the filter buttons only hide the rows outside the chosen area. */
  const codeMapRows = Array.from(document.querySelectorAll('#codeMapBody tr[data-cat]'));
  const codeMapFilters = document.getElementById('codeMapFilters');
  let activeCodeCat = 'all';

  function renderCodeMap() {
    codeMapRows.forEach((row) => {
      row.hidden = activeCodeCat !== 'all' && row.dataset.cat !== activeCodeCat;
    });
  }

  codeMapFilters.querySelectorAll('[data-cat]').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeCodeCat = btn.dataset.cat;
      codeMapFilters.querySelectorAll('[data-cat]').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      renderCodeMap();
    });
  });
  renderCodeMap();

  /* ============================================================
     12. MOBILE MENU & SCROLL-SPY
     ============================================================ */
  const mobileMenuBtn = document.getElementById('mobileMenuBtn');
  const mobileNav = document.getElementById('mobileNav');

  function closeMobileNav(restoreFocus = false) {
    if (!mobileNav.classList.contains('is-open')) return;
    mobileNav.classList.remove('is-open');
    mobileMenuBtn.setAttribute('aria-expanded', 'false');
    if (restoreFocus) mobileMenuBtn.focus();
  }

  mobileMenuBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = mobileNav.classList.toggle('is-open');
    mobileMenuBtn.setAttribute('aria-expanded', String(open));
  });
  mobileNav.querySelectorAll('a').forEach((a) => {
    a.addEventListener('click', () => closeMobileNav(false));
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeMobileNav(true);
  });
  document.addEventListener('click', (e) => {
    if (!mobileNav.contains(e.target) && !mobileMenuBtn.contains(e.target)) {
      closeMobileNav(false);
    }
  });

  // The phone menu marks the current section too, so opening it shows where you are.
  const navLinks = document.querySelectorAll('.nav-link, .mobile-nav-list a[data-section]');
  const sections = ['finding', 'checker', 'benchmarks', 'engine', 'run-it']
    .map((id) => document.getElementById(id))
    .filter(Boolean);

  if ('IntersectionObserver' in window && sections.length) {
    const secObs = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const id = entry.target.id;
        navLinks.forEach((l) => {
          if (l.dataset.section === id) l.setAttribute('aria-current', 'location');
          else l.removeAttribute('aria-current');
        });
      });
    }, { rootMargin: '-25% 0px -60% 0px' });
    sections.forEach((s) => secObs.observe(s));
  }
})();
