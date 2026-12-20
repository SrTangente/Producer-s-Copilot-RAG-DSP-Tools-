/* Producer's Copilot page: compose, follow the job, then show the score, stems and master.
   Vanilla JS, no dependencies. The visitor's API key never goes into URLs, logs or the console. */
(() => {
  'use strict';

  // ---------------------------------------------------------------------------------------
  // Constants and small helpers
  // ---------------------------------------------------------------------------------------

  const POLL_MS = 1500;
  const MAX_BACKOFF_MS = 15000;
  const HUM_MAX_S = 20;
  const KEY_STORE = 'copilot.key';
  const LIMITS_MB = { reference: 60, melody: 5, image: 8 };
  const EXTENSIONS = {
    reference: ['.wav', '.flac', '.aif', '.aiff', '.ogg', '.mp3', '.m4a'],
    image: ['.png', '.jpg', '.jpeg', '.webp'],
  };
  // Recorder formats the API accepts, in order of preference, with the filename it needs
  const HUM_FORMATS = [['audio/webm', 'hum.webm'], ['audio/ogg', 'hum.ogg'], ['audio/mp4', 'hum.m4a']];
  const BANDS = [
    ['sub', 'Sub', '20–60 Hz'], ['low', 'Low', '60–250 Hz'], ['low_mid', 'Low mid', '250 Hz–2 kHz'],
    ['high_mid', 'High mid', '2–6 kHz'], ['high', 'High', '6–20 kHz'],
  ];
  const STAGES = ['understanding', 'composing', 'rendering', 'mixing', 'mastering', 'encoding'];
  // Lane order in the piano roll (top to bottom) and the colour token for each role
  const ROLE_ORDER = ['lead', 'pluck', 'keys', 'pad', 'bass', 'hat_open', 'hat_closed', 'clap',
    'snare', 'kick', 'fx', 'texture'];
  const ROLE_COLOR = {
    lead: '--t-lead', pluck: '--t-pluck', keys: '--t-keys', pad: '--t-pad', bass: '--t-bass',
    hat_open: '--t-hat', hat_closed: '--t-hat', clap: '--t-clap', snare: '--t-snare',
    kick: '--t-kick', fx: '--t-fx', texture: '--t-texture',
  };
  const TONAL = new Set(['lead', 'pluck', 'keys', 'pad', 'bass']);
  const SOURCE_INFO = {
    text: ['from your text', '<path d="M4 6h16M4 12h10M4 18h13"/>'],
    melody: ['from your hummed melody', '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>'],
    reference: ['measured in your reference', '<path d="M9 18V5l11-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="17" cy="16" r="3"/>'],
    image: ['read from your image', '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="m21 17-5-5-9 8"/>'],
    default: ['genre default', '<circle cx="12" cy="12" r="8"/><path d="M12 8v4l3 2"/>'],
  };

  const $ = (id) => document.getElementById(id);
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const colorScheme = window.matchMedia('(prefers-color-scheme: dark)');

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') node.className = v;
      else if (k === 'text') node.textContent = v;
      else if (k === 'html') node.innerHTML = v;
      else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? '' : v);
    }
    for (const c of children) if (c !== null && c !== undefined) node.append(c);
    return node;
  }

  function fmtTime(s) {
    if (!Number.isFinite(s) || s < 0) s = 0;
    const m = Math.floor(s / 60);
    return `${m}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  }

  const fmtDb = (v, digits = 1) => (Number.isFinite(v)
    ? `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(digits)}` : '–');

  /** "lo-fi-song-structure" -> "Lo-fi song structure"; "hat_closed" -> "Hat closed". */
  function prettify(id) {
    const words = String(id).replace(/[_-]+/g, ' ').trim().replace(/\blo fi\b/gi, 'lo-fi');
    return words.charAt(0).toUpperCase() + words.slice(1);
  }

  const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function scrollToEl(node) {
    node.scrollIntoView({ behavior: reducedMotion.matches ? 'auto' : 'smooth', block: 'start' });
  }

  function randomSeed() {
    const a = new Uint32Array(1);
    window.crypto.getRandomValues(a);
    return a[0];
  }

  // Storage can throw (private mode, blocked cookies): every call is guarded
  const store = {
    get(k) { try { return window.localStorage.getItem(k); } catch (_) { return null; } },
    set(k, v) { try { window.localStorage.setItem(k, v); return true; } catch (_) { return false; } },
    del(k) { try { window.localStorage.removeItem(k); } catch (_) { /* nothing to remove */ } },
  };

  // ---------------------------------------------------------------------------------------
  // API
  // ---------------------------------------------------------------------------------------

  class ApiError extends Error {
    constructor(status, detail) {
      super(typeof detail === 'string' ? detail : `HTTP ${status}`);
      this.status = status;
      this.detail = detail;
    }
  }

  async function request(path, options) {
    let res;
    try {
      res = await fetch(path, options);
    } catch (_) {
      throw new ApiError(0, null);
    }
    if (!res.ok) {
      let detail = null;
      try { detail = (await res.json()).detail; } catch (_) { /* not JSON */ }
      throw new ApiError(res.status, detail);
    }
    return res;
  }

  const getJSON = async (path) => (await request(path)).json();
  const isExpired = (err) => err instanceof ApiError && err.status === 404;

  /** A sentence a person can act on, for any API failure. */
  function humanError(err) {
    if (!(err instanceof ApiError)) return 'Something went wrong. Please try again.';
    const detail = typeof err.detail === 'string' ? err.detail : '';
    switch (err.status) {
      case 0: return "Couldn't reach the server. Check your connection and try again.";
      case 413: return `That file is too large${detail ? ` (${detail.replace(/\.$/, '')})` : ''}. Try a shorter or smaller one.`;
      case 415: return `That file format isn't supported. ${detail}`.trim();
      case 422:
        if (detail) return detail;
        if (Array.isArray(err.detail) && err.detail.length) {
          const first = err.detail[0];
          const field = (first.loc || []).slice(-1)[0];
          return `Please check the ${field ? prettify(field).toLowerCase() : 'inputs'}: ${first.msg}.`;
        }
        return 'Some of the inputs are not valid.';
      case 429: return detail || "You've reached this hour's limit. Please try again later.";
      case 503: return detail && detail !== 'busy'
        ? detail : 'The studio is busy right now. Please try again in a minute.';
      default: return `The server had a problem (HTTP ${err.status}). Please try again.`;
    }
  }

  // ---------------------------------------------------------------------------------------
  // Header status and genres
  // ---------------------------------------------------------------------------------------

  let genres = {};

  async function loadHealth() {
    const pill = $('engine');
    try {
      const h = await getJSON('/health');
      pill.classList.add('ok');
      const queue = h.queue ? ` · ${h.queue} in the queue` : '';
      $('engine-text').textContent = `Studio online${queue}`;
    } catch (_) {
      pill.classList.add('down');
      $('engine-text').textContent = 'Studio offline';
    }
  }

  async function loadGenres() {
    try {
      for (const g of await getJSON('/genres')) genres[g.id] = g;
    } catch (_) { genres = {}; }
  }

  const genreName = (id) => (genres[id] ? genres[id].name : prettify(id || ''));

  // ---------------------------------------------------------------------------------------
  // The form: text, files, hummed melody, duration, key
  // ---------------------------------------------------------------------------------------

  const form = $('compose-form');
  const textArea = $('text');
  const keyInput = $('api-key');
  const rememberBox = $('remember-key');
  const files = { reference: null, image: null, melody: null }; // melody: {blob, name}

  function showFormError(message) {
    const box = $('form-error');
    box.textContent = message || '';
    box.hidden = !message;
  }

  textArea.addEventListener('input', () => {
    $('text-count').textContent = `${textArea.value.length} / 500`;
  });

  // Key: kept in localStorage only while "remember" is ticked; unticking deletes it.
  (function initKey() {
    const saved = store.get(KEY_STORE);
    if (saved) {
      keyInput.value = saved;
      rememberBox.checked = true;
    }
    rememberBox.addEventListener('change', () => {
      if (rememberBox.checked && keyInput.value.trim()) store.set(KEY_STORE, keyInput.value.trim());
      if (!rememberBox.checked) store.del(KEY_STORE);
    });
    keyInput.addEventListener('input', () => {
      if (!rememberBox.checked) return;
      if (keyInput.value.trim()) store.set(KEY_STORE, keyInput.value.trim());
      else store.del(KEY_STORE);
    });
  }());

  function setFile(field, file) {
    const card = $(field === 'reference' ? 'ref-card' : 'img-card');
    const nameEl = $(`${field}-name`);
    const clear = card.querySelector('.clear');
    files[field] = file;
    card.classList.toggle('has-file', !!file);
    nameEl.hidden = !file;
    nameEl.textContent = file ? `${file.name} · ${(file.size / 1048576).toFixed(1)} MB` : '';
    clear.hidden = !file;
    if (field === 'image') {
      const img = $('image-preview');
      if (img.src) URL.revokeObjectURL(img.src);
      img.hidden = !file;
      if (file) img.src = URL.createObjectURL(file); else img.removeAttribute('src');
    }
  }

  function checkFile(field, file) {
    const ext = `.${file.name.split('.').pop().toLowerCase()}`;
    if (!EXTENSIONS[field].includes(ext)) {
      return `That ${field} format isn't supported. Use one of: ${EXTENSIONS[field].join(', ')}.`;
    }
    if (file.size > LIMITS_MB[field] * 1048576) {
      return `That ${field} is larger than ${LIMITS_MB[field]} MB. Try a smaller file.`;
    }
    return null;
  }

  for (const field of ['reference', 'image']) {
    const input = $(field);
    input.addEventListener('change', () => {
      const file = input.files && input.files[0];
      input.value = '';
      if (!file) return;
      const problem = checkFile(field, file);
      showFormError(problem);
      if (!problem) setFile(field, file);
    });
  }
  for (const btn of document.querySelectorAll('[data-clear]')) {
    btn.addEventListener('click', () => {
      const field = btn.dataset.clear;
      setFile(field, null);
      $(field).focus();
    });
  }

  // --- hummed melody (MediaRecorder, stops by itself at 20 s) ---

  const hum = { recorder: null, stream: null, timer: null, stopAt: null, started: 0, meter: null };

  function humFormat() {
    if (typeof window.MediaRecorder === 'undefined') return null;
    const supported = (t) => (typeof MediaRecorder.isTypeSupported === 'function'
      ? MediaRecorder.isTypeSupported(t) : false);
    return HUM_FORMATS.find(([type]) => supported(type)) || null;
  }

  function nameForType(type) {
    const match = HUM_FORMATS.find(([t]) => (type || '').startsWith(t));
    return match ? match[1] : null;
  }

  function setHum(blob, name) {
    const preview = $('hum-preview');
    if (preview.src) URL.revokeObjectURL(preview.src);
    files.melody = blob ? { blob, name } : null;
    $('hum-card').classList.toggle('has-file', !!blob);
    preview.hidden = !blob;
    $('hum-clear').hidden = !blob;
    if (blob) preview.src = URL.createObjectURL(blob); else preview.removeAttribute('src');
    $('rec-label').textContent = blob ? 'Record again' : 'Record';
  }

  function stopMeter() {
    if (hum.meter) {
      cancelAnimationFrame(hum.meter.raf);
      hum.meter.ctx.close().catch(() => {});
      hum.meter = null;
    }
    $('rec-meter').hidden = true;
  }

  function startMeter(stream) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    const ctx = new Ctx();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    ctx.createMediaStreamSource(stream).connect(analyser);
    const data = new Float32Array(analyser.fftSize);
    const fill = $('rec-meter-fill');
    $('rec-meter').hidden = false;
    hum.meter = { ctx, raf: 0 };
    const draw = () => {
      analyser.getFloatTimeDomainData(data);
      let sum = 0;
      for (const v of data) sum += v * v;
      const db = 10 * Math.log10(sum / data.length + 1e-12);
      fill.style.width = `${Math.max(0, Math.min(100, (db + 60) * (100 / 60)))}%`;
      hum.meter.raf = requestAnimationFrame(draw);
    };
    draw();
  }

  async function startRecording() {
    const format = humFormat();
    const status = $('rec-status');
    if (!format && typeof window.MediaRecorder === 'undefined') {
      status.textContent = "Recording isn't supported in this browser.";
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      status.textContent = err && err.name === 'NotAllowedError'
        ? 'Microphone access was blocked. Allow it in the browser to hum a melody.'
        : 'No microphone was found.';
      return;
    }
    let recorder;
    try {
      recorder = format ? new MediaRecorder(stream, { mimeType: format[0] }) : new MediaRecorder(stream);
    } catch (_) {
      stream.getTracks().forEach((t) => t.stop());
      status.textContent = "This browser can't record in a format the composer reads.";
      return;
    }
    const chunks = [];
    hum.recorder = recorder;
    hum.stream = stream;
    recorder.addEventListener('dataavailable', (e) => { if (e.data && e.data.size) chunks.push(e.data); });
    recorder.addEventListener('stop', () => {
      clearInterval(hum.timer);
      clearTimeout(hum.stopAt);
      stopMeter();
      stream.getTracks().forEach((t) => t.stop());
      hum.recorder = null;
      $('rec-btn').classList.remove('recording');
      const type = recorder.mimeType || (format && format[0]) || '';
      const name = nameForType(type);
      const seconds = (performance.now() - hum.started) / 1000;
      if (!name) {
        status.textContent = "This browser records in a format the composer can't read.";
        return;
      }
      if (!chunks.length || seconds < 1) {
        status.textContent = 'That was too short. Hum for a few seconds.';
        setHum(null);
        return;
      }
      setHum(new Blob(chunks, { type }), name);
      status.textContent = `Recorded ${fmtTime(seconds)}`;
    });
    recorder.start(250);
    hum.started = performance.now();
    $('rec-btn').classList.add('recording');
    $('rec-label').textContent = 'Stop';
    startMeter(stream);
    const tick = () => {
      const s = (performance.now() - hum.started) / 1000;
      status.textContent = `Recording ${fmtTime(s)} / ${fmtTime(HUM_MAX_S)}`;
    };
    tick();
    hum.timer = setInterval(tick, 250);
    hum.stopAt = setTimeout(() => { if (recorder.state !== 'inactive') recorder.stop(); }, HUM_MAX_S * 1000);
  }

  $('rec-btn').addEventListener('click', () => {
    if (hum.recorder && hum.recorder.state !== 'inactive') hum.recorder.stop();
    else startRecording();
  });
  $('hum-clear').addEventListener('click', () => {
    setHum(null);
    $('rec-status').textContent = '';
    $('rec-btn').focus();
  });
  if (!window.MediaRecorder || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $('rec-btn').disabled = true;
    $('rec-status').textContent = "Recording isn't available in this browser.";
  }

  // ---------------------------------------------------------------------------------------
  // Submitting and following a job
  // ---------------------------------------------------------------------------------------

  let lastRequest = null; // the inputs of the latest submission, for "Another take" and retries
  const job = { id: null, timer: null, delay: POLL_MS, started: 0, clock: null };

  function readForm() {
    const checked = form.querySelector('input[name="duration"]:checked');
    return {
      text: textArea.value.trim(),
      duration: checked ? Number(checked.value) : 90,
      seed: randomSeed(),
      reference: files.reference,
      image: files.image,
      melody: files.melody,
    };
  }

  function buildBody(req) {
    const body = new FormData();
    body.append('text', req.text);
    body.append('duration', String(req.duration));
    body.append('seed', String(req.seed));
    if (req.reference) body.append('reference', req.reference, req.reference.name);
    if (req.image) body.append('image', req.image, req.image.name);
    if (req.melody) body.append('melody', req.melody.blob, req.melody.name);
    const key = keyInput.value.trim();
    if (key) body.append('anthropic_key', key);
    return body;
  }

  function setBusy(busy) {
    $('compose-btn').disabled = busy;
    $('another-btn').disabled = busy;
    $('problem-retry').disabled = busy;
  }

  async function submit(req) {
    if (job.id) return;
    lastRequest = req;
    showFormError(null);
    hideProblem();
    setBusy(true);
    showProgress();
    try {
      const res = await request('/compose', { method: 'POST', body: buildBody(req) });
      const { job_id: id } = await res.json();
      followJob(id);
    } catch (err) {
      setBusy(false);
      $('progress').hidden = true;
      stopClock();
      showFormError(humanError(err));
      if (!$('result').hidden) $('form-error').scrollIntoView({ block: 'nearest' });
    }
  }

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    if (hum.recorder) { showFormError('Stop the recording first.'); return; }
    submit(readForm());
  });

  function followJob(id) {
    job.id = id;
    job.delay = POLL_MS;
    try { window.history.replaceState(null, '', `#job=${id}`); } catch (_) { /* file:// or sandbox */ }
    poll();
  }

  function stopFollowing() {
    clearTimeout(job.timer);
    job.id = null;
    stopClock();
    setBusy(false);
  }

  async function poll() {
    const id = job.id;
    if (!id) return;
    let status;
    try {
      status = await getJSON(`/jobs/${encodeURIComponent(id)}`);
    } catch (err) {
      if (job.id !== id) return;
      if (isExpired(err)) {
        stopFollowing();
        $('progress').hidden = true;
        showExpired();
        return;
      }
      job.delay = Math.min(job.delay * 2, MAX_BACKOFF_MS);
      $('progress-detail').textContent = `Lost contact with the server; trying again in ${Math.round(job.delay / 1000)} s…`;
      job.timer = setTimeout(poll, job.delay);
      return;
    }
    if (job.id !== id) return;
    job.delay = POLL_MS;
    renderProgress(status);
    if (status.state === 'done') {
      stopFollowing();
      try {
        await showJobResult(id, status.result);
      } catch (err) {
        if (isExpired(err)) showExpired();
        else showProblem(humanError(err), !!lastRequest);
      }
      $('progress').hidden = true;
    } else if (status.state === 'failed') {
      stopFollowing();
      $('progress').hidden = true;
      showProblem(`This track couldn't be made: ${status.error || 'unknown error'}`, !!lastRequest);
    } else {
      job.timer = setTimeout(poll, POLL_MS);
    }
  }

  // --- progress panel ---

  function stageWords(stage) {
    if (!stage) return 'Starting…';
    if (stage.startsWith('rendering:')) return `Rendering the ${prettify(stage.slice(10)).toLowerCase()}`;
    return {
      understanding: 'Understanding what you asked for',
      composing: 'Composing the arrangement',
      mixing: 'Mixing the stems',
      mastering: 'Mastering',
      encoding: 'Encoding WAV and MP3',
      done: 'Done',
    }[stage] || prettify(stage);
  }

  function stopClock() {
    clearInterval(job.clock);
    job.clock = null;
  }

  function showProgress() {
    const panel = $('progress');
    panel.hidden = false;
    $('stage-title').textContent = 'Sending your request…';
    $('progress-detail').textContent = '';
    setProgress(0);
    for (const li of $('stages').children) li.className = '';
    job.started = performance.now();
    stopClock();
    const tick = () => { $('progress-elapsed').textContent = fmtTime((performance.now() - job.started) / 1000); };
    tick();
    job.clock = setInterval(tick, 500);
    scrollToEl(panel);
  }

  function setProgress(fraction) {
    const pct = Math.round(Math.max(0, Math.min(1, fraction)) * 100);
    $('progress-fill').style.width = `${pct}%`;
    $('progress-bar').setAttribute('aria-valuenow', String(pct));
  }

  function renderProgress(s) {
    if (s.state === 'queued') {
      $('stage-title').textContent = 'Waiting for the studio';
      const ahead = s.position || 0;
      $('progress-detail').textContent = ahead
        ? `${ahead} ${ahead === 1 ? 'track is' : 'tracks are'} ahead of yours in the queue.`
        : 'Yours is next.';
      setProgress(0);
      return;
    }
    $('stage-title').textContent = stageWords(s.stage);
    $('progress-detail').textContent = s.state === 'running' ? `${Math.round((s.progress || 0) * 100)} %` : '';
    setProgress(s.progress || 0);
    const current = STAGES.indexOf((s.stage || '').split(':')[0]);
    [...$('stages').children].forEach((li, i) => {
      li.className = s.state === 'done' || i < current ? 'done' : i === current ? 'now' : '';
    });
  }

  // --- expired and failed jobs ---

  function showProblem(message, canRetry) {
    $('problem-text').textContent = message;
    const retry = $('problem-retry');
    retry.textContent = canRetry ? 'Generate it again' : 'Compose a new track';
    retry.dataset.mode = canRetry ? 'retry' : 'new';
    $('problem').hidden = false;
    scrollToEl($('problem'));
  }

  function hideProblem() { $('problem').hidden = true; }

  function showExpired() {
    player.stop();
    try { window.history.replaceState(null, '', window.location.pathname); } catch (_) { /* ignore */ }
    showProblem('This track expired. Generate it again?', !!lastRequest);
  }

  $('problem-retry').addEventListener('click', () => {
    if ($('problem-retry').dataset.mode === 'retry' && lastRequest) {
      submit(lastRequest); // the same inputs and the same seed: the same song
    } else {
      hideProblem();
      scrollToEl(form);
      textArea.focus({ preventScroll: true });
    }
  });

  // ---------------------------------------------------------------------------------------
  // Player: one transport for "after master", "before master" and the stems mix
  // ---------------------------------------------------------------------------------------

  const AudioCtx = window.AudioContext || window.webkitAudioContext;

  const player = {
    song: null,
    source: 'after',
    media: { after: $('audio-after'), before: $('audio-before') },
    playing: false,
    scrubbing: false,
    raf: 0,
    matchGain: 1,
    // stems (Web Audio)
    ctx: null,
    buffers: null, // Map id -> AudioBuffer
    gains: null, // Map id -> GainNode
    loading: null,
    nodes: [],
    startedAt: 0,
    offset: 0,
    mute: new Set(),
    solo: new Set(),

    duration() {
      const el = this.media.after;
      if (this.source === 'stems' && this.buffers) {
        return Math.max(...[...this.buffers.values()].map((b) => b.duration));
      }
      const m = this.source === 'before' ? this.media.before : el;
      if (Number.isFinite(m.duration) && m.duration > 0) return m.duration;
      if (Number.isFinite(el.duration) && el.duration > 0) return el.duration;
      return this.song ? this.song.length : 0;
    },

    position() {
      if (this.source === 'stems') {
        if (!this.playing || !this.ctx) return this.offset;
        return this.offset + Math.max(0, this.ctx.currentTime - this.startedAt);
      }
      return this.media[this.source].currentTime || 0;
    },

    load(song) {
      this.stop();
      this.releaseStems();
      this.song = song;
      this.source = 'after';
      this.offset = 0;
      this.mute.clear();
      this.solo.clear();
      const { after, before } = this.media;
      after.src = song.urls.mp3;
      after.preload = 'metadata';
      before.removeAttribute('src');
      before.preload = 'none';
      if (song.urls.premaster) before.src = song.urls.premaster;
      after.load();
      before.load();
      this.applyMatch();
      this.syncUI();
    },

    stop() {
      this.pause();
      for (const m of Object.values(this.media)) {
        m.pause();
        try { m.currentTime = 0; } catch (_) { /* no media yet */ }
      }
      this.offset = 0;
      this.syncUI();
    },

    async play() {
      if (!this.song) return;
      $('player-msg').textContent = '';
      if (this.source === 'stems') {
        const ctx = this.ensureCtx(); // created inside the click, so it may start
        if (ctx.state === 'suspended') ctx.resume().catch(() => {});
        try {
          await this.ensureStems();
        } catch (err) {
          this.failStems(err);
          return;
        }
        if (this.source !== 'stems') return;
        if (this.offset >= this.duration() - 0.05) this.offset = 0;
        this.startStems(this.offset);
      } else {
        const m = this.media[this.source];
        if (m.ended) m.currentTime = 0;
        if (this.source === 'after' && this.song.urls.premaster) this.media.before.preload = 'auto';
        try {
          await m.play();
        } catch (err) {
          if (err && err.name === 'AbortError') return;
          this.mediaFailed();
          return;
        }
        this.playing = true;
      }
      this.syncUI();
      this.loop();
    },

    pause() {
      if (this.source === 'stems') {
        if (this.playing) this.offset = this.position();
        this.stopNodes();
      } else {
        this.media[this.source].pause();
      }
      this.playing = false;
      cancelAnimationFrame(this.raf);
      this.syncUI();
    },

    seek(t) {
      const dur = this.duration();
      t = Math.max(0, Math.min(dur || t, t));
      if (this.source === 'stems') {
        this.offset = t;
        if (this.playing) this.startStems(t);
      } else {
        setMediaTime(this.media[this.source], t);
      }
      this.syncUI();
    },

    /** Switch what is heard, keeping the position and the play state. */
    async setSource(source) {
      if (source === this.source || !this.song) return;
      const at = this.position();
      const wasPlaying = this.playing;
      this.pause();
      this.source = source;
      $('source-seg').querySelector(`input[value="${source}"]`).checked = true;
      if (source === 'stems') {
        this.offset = at;
        drawRoll();
      } else {
        setMediaTime(this.media[source], at);
        drawRoll();
      }
      if (wasPlaying) await this.play();
      else if (source === 'stems') this.ensureStems().catch((err) => this.failStems(err));
      this.syncUI();
    },

    ensureCtx() {
      if (!this.ctx) this.ctx = new AudioCtx();
      return this.ctx;
    },

    ensureStems() {
      if (this.buffers) return Promise.resolve();
      if (this.loading) return this.loading;
      const song = this.song;
      const ctx = this.ensureCtx();
      const ids = song.stems;
      let done = 0;
      const msg = $('player-msg');
      msg.textContent = `Loading stems 0 / ${ids.length}…`;
      $('play-btn').disabled = true;
      this.loading = Promise.all(ids.map(async (id) => {
        const res = await request(song.stemUrl(id));
        const data = await res.arrayBuffer();
        const buffer = await new Promise((resolve, reject) => {
          const p = ctx.decodeAudioData(data, resolve, reject);
          if (p && typeof p.catch === 'function') p.catch(reject);
        });
        done += 1;
        if (this.song === song) msg.textContent = `Loading stems ${done} / ${ids.length}…`;
        return [id, buffer];
      })).then((pairs) => {
        if (this.song !== song) return;
        this.buffers = new Map(pairs);
        this.gains = new Map();
        for (const id of ids) {
          const g = ctx.createGain();
          g.connect(ctx.destination);
          this.gains.set(id, g);
        }
        this.applyMix(true);
        msg.textContent = `${ids.length} stems loaded, sample-locked to one clock.`;
      }).finally(() => {
        this.loading = null;
        $('play-btn').disabled = false;
      });
      return this.loading;
    },

    failStems(err) {
      if (isExpired(err)) { showExpired(); return; }
      $('player-msg').textContent = `The stems couldn't be loaded. ${err instanceof ApiError ? humanError(err) : 'Your browser could not decode them.'}`;
      this.syncUI();
    },

    startStems(at) {
      this.stopNodes();
      const ctx = this.ctx;
      const when = ctx.currentTime + 0.05; // one start time for every stem keeps them sample-locked
      this.nodes = [];
      for (const [id, buffer] of this.buffers) {
        if (at >= buffer.duration) continue;
        const node = ctx.createBufferSource();
        node.buffer = buffer;
        node.connect(this.gains.get(id));
        node.start(when, at);
        this.nodes.push(node);
      }
      this.startedAt = when;
      this.offset = at;
      this.playing = true;
    },

    stopNodes() {
      for (const n of this.nodes) {
        try { n.stop(); } catch (_) { /* already stopped */ }
        n.disconnect();
      }
      this.nodes = [];
    },

    releaseStems() {
      this.stopNodes();
      if (this.gains) for (const g of this.gains.values()) g.disconnect();
      this.buffers = null;
      this.gains = null;
      this.loading = null;
    },

    audible(id) {
      return !this.mute.has(id) && (this.solo.size === 0 || this.solo.has(id));
    },

    applyMix(instant) {
      if (!this.gains) return;
      const now = this.ctx.currentTime;
      for (const [id, g] of this.gains) {
        const target = this.audible(id) ? 1 : 0;
        g.gain.cancelScheduledValues(now);
        if (instant) g.gain.setValueAtTime(target, now);
        else g.gain.setTargetAtTime(target, now, 0.008); // ~10 ms: no clicks
      }
    },

    /** Optional: turn the master down to the pre-master's loudness, so only tone differs. */
    applyMatch() {
      const box = $('match-loudness');
      const m = this.media.after;
      const gain = box.checked ? this.matchGain : 1;
      m.volume = gain;
      if (box.checked && Math.abs(m.volume - gain) > 0.01) {
        box.checked = false;
        box.disabled = true;
        m.volume = 1;
        $('player-msg').textContent = "This browser doesn't allow changing the volume, so loudness can't be matched.";
      }
    },

    mediaFailed() {
      this.playing = false;
      this.syncUI();
      const song = this.song;
      if (song && song.kind === 'job') {
        getJSON(`/jobs/${encodeURIComponent(song.id)}`)
          .then(() => { $('player-msg').textContent = "This audio couldn't be played."; })
          .catch((err) => (isExpired(err) ? showExpired() : null));
      } else {
        $('player-msg').textContent = "This audio couldn't be played.";
      }
    },

    loop() {
      cancelAnimationFrame(this.raf);
      const step = () => {
        if (this.source === 'stems' && this.playing && this.position() >= this.duration()) {
          this.pause();
          this.offset = 0;
        }
        this.syncUI();
        if (this.playing) this.raf = requestAnimationFrame(step);
      };
      this.raf = requestAnimationFrame(step);
    },

    syncUI() {
      const dur = this.duration();
      const pos = Math.min(this.position(), dur || Infinity);
      const btn = $('play-btn');
      btn.classList.toggle('playing', this.playing);
      btn.setAttribute('aria-label', this.playing ? 'Pause' : 'Play');
      const seek = $('seek');
      seek.max = String(Math.max(1, Math.round(dur * 10) / 10));
      if (!this.scrubbing) seek.value = String(pos);
      const shown = this.scrubbing ? Number(seek.value) : pos;
      seek.style.setProperty('--pct', `${dur ? (shown / dur) * 100 : 0}%`);
      seek.setAttribute('aria-valuetext', `${fmtTime(shown)} of ${fmtTime(dur)}`);
      $('t-cur').textContent = fmtTime(shown);
      $('t-dur').textContent = fmtTime(dur);
      drawPlayheads(shown);
    },
  };

  function setMediaTime(m, t) {
    if (m.readyState >= 1) {
      m.currentTime = t;
    } else {
      m.addEventListener('loadedmetadata', () => { m.currentTime = t; }, { once: true });
      if (m.preload === 'none') m.preload = 'metadata';
      m.load();
    }
  }

  for (const [name, m] of Object.entries(player.media)) {
    m.addEventListener('ended', () => {
      if (player.source !== name) return;
      player.playing = false;
      cancelAnimationFrame(player.raf);
      player.syncUI();
    });
    m.addEventListener('loadedmetadata', () => player.syncUI());
    m.addEventListener('error', () => {
      if (player.source === name && m.getAttribute('src')) player.mediaFailed();
    });
  }

  $('play-btn').addEventListener('click', () => (player.playing ? player.pause() : player.play()));

  const seekInput = $('seek');
  seekInput.addEventListener('input', () => { player.scrubbing = true; player.syncUI(); });
  seekInput.addEventListener('change', () => {
    player.scrubbing = false;
    player.seek(Number(seekInput.value));
  });
  seekInput.addEventListener('blur', () => { player.scrubbing = false; });

  for (const radio of $('source-seg').querySelectorAll('input')) {
    radio.addEventListener('change', () => { if (radio.checked) player.setSource(radio.value); });
  }
  $('match-loudness').addEventListener('change', () => player.applyMatch());

  // Space plays and pauses anywhere outside a form control
  document.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' || $('result').hidden || !player.song) return;
    const t = e.target;
    if (t.closest && t.closest('input, textarea, select, button, a, [contenteditable], audio')) return;
    e.preventDefault();
    $('play-btn').click();
  });

  // ---------------------------------------------------------------------------------------
  // The result: a song from a job or a demo
  // ---------------------------------------------------------------------------------------

  let song = null;

  function songLength(score) {
    return score && score.bpm ? (score.total_beats * 60) / score.bpm : 0;
  }

  async function showJobResult(id, result) {
    const base = `/jobs/${encodeURIComponent(id)}`;
    const score = await getJSON(`${base}/files/score.json`);
    const brief = result.brief || {};
    showSong({
      kind: 'job',
      id,
      brief,
      score,
      report: result.report,
      notes: result.notes || [],
      engine: result.plan_engine,
      timings: result.timings || {},
      stems: Object.keys((result.files && result.files.stems) || {}),
      urls: { mp3: `${base}/files/track.mp3`, wav: `${base}/files/track.wav`, premaster: `${base}/files/premaster.mp3` },
      stemUrl: (track) => `${base}/stems/${encodeURIComponent(track)}.mp3`,
      length: songLength(score),
      canRetake: !!lastRequest,
    });
  }

  function songTitle(s) {
    if (s.title) return s.title;
    const b = s.brief || {};
    const mood = b.mood ? prettify(b.mood) : '';
    const g = genreName(b.genre || (s.score && s.score.genre));
    return `${mood} ${mood ? g.toLowerCase() : g}`.trim() || 'Your track';
  }

  function showSong(s) {
    song = s;
    const b = s.brief || {};
    const sc = s.score || {};
    $('result-eyebrow').textContent = s.kind === 'demo' ? 'Demo track' : 'Your track';
    $('result-h').textContent = songTitle(s);
    const facts = [
      sc.bpm || b.bpm ? `${Math.round(sc.bpm || b.bpm)} BPM` : null,
      sc.key || b.key || null,
      s.length ? fmtTime(s.length) : null,
      b.seed !== undefined ? `seed ${b.seed}` : null,
    ].filter(Boolean);
    $('result-sub').textContent = facts.join(' · ');
    $('another-btn').hidden = !s.canRetake;
    $('new-btn').textContent = s.kind === 'demo' ? 'Back' : 'Start over';

    renderUnderstood(s);
    renderDownloads(s);
    renderMixer(s);
    renderMaster(s);
    renderReasons(s);
    $('roll').closest('section').hidden = !s.score;

    const hasBefore = !!s.urls.premaster;
    const hasStems = s.stems && s.stems.length > 0;
    $('source-seg').querySelector('input[value="before"]').disabled = !hasBefore;
    $('source-seg').querySelector('input[value="stems"]').disabled = !hasStems;
    $('src-before-l').hidden = !hasBefore;
    $('src-stems-l').hidden = !hasStems;
    $('source-seg').closest('fieldset').hidden = !hasBefore && !hasStems;
    $('match-wrap').hidden = !(hasBefore && s.report);
    $('player-msg').textContent = '';
    $('source-seg').querySelector('input[value="after"]').checked = true;

    $('demos').hidden = true;
    hideProblem();
    $('result').hidden = false;
    player.load(s);
    layoutCharts();
    scrollToEl($('result'));
    $('result-h').focus({ preventScroll: true });
  }

  function closeResult() {
    player.stop();
    player.releaseStems();
    player.song = null;
    song = null;
    $('result').hidden = true;
    $('demos').hidden = false;
    try { window.history.replaceState(null, '', window.location.pathname); } catch (_) { /* ignore */ }
    scrollToEl(form);
    textArea.focus({ preventScroll: true });
  }

  $('new-btn').addEventListener('click', closeResult);
  $('another-btn').addEventListener('click', () => {
    if (!lastRequest) return;
    submit({ ...lastRequest, seed: randomSeed() }); // same inputs, a new seed
  });

  // --- understood ---

  function provIcon(source) {
    const [label, svg] = SOURCE_INFO[source] || SOURCE_INFO.default;
    return el('span', {
      class: `prov ${source === 'default' || !SOURCE_INFO[source] ? 'default' : ''}`,
      title: prettify(label),
      html: `<svg viewBox="0 0 24 24" aria-hidden="true">${svg}</svg>`,
    });
  }

  function energyWords(e) {
    if (e < 0.34) return 'low';
    if (e < 0.67) return 'medium';
    return 'high';
  }

  function renderUnderstood(s) {
    const section = $('understood');
    const b = s.brief;
    section.hidden = !b || !b.genre;
    if (section.hidden) return;
    const prov = b.provenance || {};
    const fields = [
      ['genre', 'Genre', genreName(b.genre)],
      ['bpm', 'Tempo', `${Math.round(b.bpm)} BPM`],
      ['key', 'Key', b.key],
      ['mood', 'Mood', prettify(b.mood || '')],
      ['energy', 'Energy', `${energyWords(b.energy)} · ${Math.round(b.energy * 100)} %`],
    ];
    const chips = $('chips');
    chips.replaceChildren();
    const used = new Set();
    for (const [name, label, value] of fields) {
      const source = prov[name] || 'default';
      used.add(SOURCE_INFO[source] ? source : 'default');
      const words = (SOURCE_INFO[source] || SOURCE_INFO.default)[0];
      chips.append(el('li', { class: 'chip' },
        provIcon(source),
        el('span', { class: 'chip-k', text: label }),
        el('span', { class: 'chip-v', text: value }),
        el('span', { class: 'visually-hidden', text: `, ${words}` })));
    }
    const legend = $('prov-legend');
    legend.replaceChildren();
    for (const source of Object.keys(SOURCE_INFO)) {
      if (!used.has(source)) continue;
      legend.append(el('span', { 'aria-hidden': 'true' }, provIcon(source), SOURCE_INFO[source][0]));
    }
    const notes = $('notes');
    notes.replaceChildren(...(s.notes || []).map((n) => el('li', { text: n.charAt(0).toUpperCase() + n.slice(1) })));
    notes.hidden = !(s.notes && s.notes.length);
  }

  // --- downloads ---

  function renderDownloads(s) {
    const box = $('downloads');
    box.replaceChildren();
    const name = songTitle(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'track';
    if (s.urls.wav) box.append(el('a', { class: 'btn btn-ghost', href: s.urls.wav, download: `${name}.wav`, text: 'WAV' }));
    box.append(el('a', { class: 'btn btn-ghost', href: s.urls.mp3, download: `${name}.mp3`, text: 'MP3' }));
    for (const a of box.children) a.prepend(el('span', { class: 'visually-hidden', text: 'Download ' }));
  }

  // --- mixer ---

  function trackColor(role) { return cssVar(ROLE_COLOR[role] || '--t-fx'); }

  function orderedTracks(score) {
    const rank = (t) => { const i = ROLE_ORDER.indexOf(t.role); return i < 0 ? ROLE_ORDER.length : i; };
    return [...((score && score.tracks) || [])].sort((a, b) => rank(a) - rank(b));
  }

  function renderMixer(s) {
    const section = $('mixer');
    section.hidden = !(s.stems && s.stems.length);
    if (section.hidden) return;
    const stats = new Map(((s.report && s.report.stems) || []).map((x) => [x.id, x]));
    const strips = $('strips');
    strips.replaceChildren();
    const tracks = orderedTracks(s.score).filter((t) => s.stems.includes(t.id));
    for (const id of s.stems) if (!tracks.find((t) => t.id === id)) tracks.push({ id, role: (stats.get(id) || {}).role || 'fx' });
    for (const t of tracks) {
      const st = stats.get(t.id) || {};
      const meta = [prettify(t.role), st.preset || t.preset ? prettify(st.preset || t.preset) : null,
        Number.isFinite(st.peak_db) ? `peak ${fmtDb(st.peak_db)} dB` : null,
        Number.isFinite(st.rms_db) ? `RMS ${fmtDb(st.rms_db)} dB` : null].filter(Boolean).join(' · ');
      const level = Number.isFinite(st.rms_db) ? Math.max(0, Math.min(100, ((st.rms_db + 48) / 48) * 100)) : 0;
      const name = prettify(t.id);
      const mute = el('button', { type: 'button', class: 'm', 'aria-pressed': 'false', 'aria-label': `Mute ${name}`, text: 'M' });
      const solo = el('button', { type: 'button', class: 's', 'aria-pressed': 'false', 'aria-label': `Solo ${name}`, text: 'S' });
      mute.addEventListener('click', () => toggleStrip(t.id, 'mute'));
      solo.addEventListener('click', () => toggleStrip(t.id, 'solo'));
      strips.append(el('li', { class: 'strip', 'data-id': t.id },
        el('span', { class: 'swatch', style: `background:${trackColor(t.role)}` }),
        el('div', {}, el('p', { class: 'strip-name', text: name }), el('p', { class: 'strip-meta', text: meta })),
        el('span', { class: 'strip-level', title: 'RMS level of the stem', 'aria-hidden': 'true' },
          el('span', { style: `width:${level}%` })),
        el('div', { class: 'ms', role: 'group', 'aria-label': name }, mute, solo)));
    }
  }

  function toggleStrip(id, kind) {
    const set = player[kind];
    if (set.has(id)) set.delete(id); else set.add(id);
    for (const li of $('strips').children) {
      const tid = li.dataset.id;
      li.querySelector('.m').setAttribute('aria-pressed', String(player.mute.has(tid)));
      li.querySelector('.s').setAttribute('aria-pressed', String(player.solo.has(tid)));
      li.classList.toggle('silent', !player.audible(tid));
    }
    player.applyMix(false);
    if (player.source !== 'stems') player.setSource('stems'); // the mixer is heard in stems mode
    else drawRoll();
  }

  // --- master ---

  function stat(label, before, after, unit, extra) {
    const dd = el('dd');
    if (before !== null) dd.append(el('span', { text: before }), el('span', { class: 'arrow', text: ' → ' }));
    dd.append(el('span', { class: 'after', text: after }), ` ${unit}`);
    if (extra) dd.append(el('span', { class: 'arrow', text: ` ${extra}` }));
    return el('div', { class: 'stat' }, el('dt', { text: label }), dd);
  }

  function lufsTarget(s) {
    const g = genres[(s.brief && s.brief.genre) || (s.score && s.score.genre)];
    return g ? g.lufs_target : -14;
  }

  function renderMaster(s) {
    const section = $('master');
    const m = s.report && s.report.master;
    section.hidden = !m;
    if (!m) return;
    const { before, after } = m;
    const target = lufsTarget(s);
    $('master-stats').replaceChildren(
      stat('Integrated loudness', fmtDb(before.lufs_i), fmtDb(after.lufs_i), 'LUFS', `(target ${fmtDb(target, 0)})`),
      stat('True peak', fmtDb(before.true_peak_dbfs), fmtDb(after.true_peak_dbfs), 'dBTP',
        Number.isFinite(m.ceiling_db) ? `(ceiling ${fmtDb(m.ceiling_db)})` : ''),
      stat('Loudness range', before.lra.toFixed(1), after.lra.toFixed(1), 'LU'),
      stat('Gain applied', null, fmtDb(m.gain_db), 'dB', m.iterations ? `in ${m.iterations} ${m.iterations === 1 ? 'pass' : 'passes'}` : ''),
    );
    const diff = before.lufs_i - after.lufs_i;
    player.matchGain = Math.min(1, 10 ** (diff / 20));
    $('match-label').textContent = `Match loudness (master ${fmtDb(Math.min(0, diff))} dB)`;
    $('match-wrap').title = 'Off: you hear exactly what mastering does, level included. On: the master is turned down to the pre-master loudness, so you compare tone and dynamics only.';
    $('match-loudness').checked = false;
    $('match-loudness').disabled = false;

    $('loud-chart').setAttribute('aria-label', `Short-term loudness over time. Before master: integrated ${fmtDb(before.lufs_i)} LUFS. After master: ${fmtDb(after.lufs_i)} LUFS, target ${fmtDb(target, 0)} LUFS.`);
    $('band-chart').setAttribute('aria-label', `Energy per band before and after the master: ${BANDS.map(([k, n]) => `${n} ${fmtDb(before.bands[k])} to ${fmtDb(after.bands[k])} dB`).join('; ')}.`);
    renderTables(m);
  }

  function renderTables(m) {
    for (const fig of document.querySelectorAll('#master .chart')) {
      const old = fig.querySelector('details');
      if (old) old.remove();
    }
    const [loudFig, bandFig] = document.querySelectorAll('#master .chart');
    const rows = [];
    const n = Math.min(m.before.short_term.length, m.after.short_term.length);
    for (let i = 0; i < n; i += 5) {
      rows.push(el('tr', {}, el('td', { text: fmtTime(i + 1.5) }),
        el('td', { text: fmtDb(m.before.short_term[i]) }), el('td', { text: fmtDb(m.after.short_term[i]) })));
    }
    loudFig.append(dataTable('Show the numbers', ['Time', 'Before (LUFS)', 'After (LUFS)'], rows));
    bandFig.append(dataTable('Show the numbers', ['Band', 'Before (dB)', 'After (dB)'],
      BANDS.map(([k, name, hz]) => el('tr', {}, el('td', { text: `${name} (${hz})` }),
        el('td', { text: fmtDb(m.before.bands[k]) }), el('td', { text: fmtDb(m.after.bands[k]) })))));
  }

  function dataTable(summary, head, rows) {
    return el('details', { class: 'data' }, el('summary', { text: summary }),
      el('div', { class: 'table-wrap' }, el('table', {},
        el('thead', {}, el('tr', {}, ...head.map((h) => el('th', { scope: 'col', text: h })))),
        el('tbody', {}, ...rows))));
  }

  // --- how it was made ---

  function renderReasons(s) {
    const section = $('how');
    const reasons = (s.score && s.score.reasons) || [];
    section.hidden = !reasons.length;
    if (!reasons.length) return;
    $('reasons').replaceChildren(...reasons.map((r) => el('li', {},
      el('p', { class: 'reason-text', text: r.decision }),
      r.sources && r.sources.length
        ? el('p', { class: 'sources' }, el('span', { class: 'visually-hidden', text: 'Sources: ' }),
          ...r.sources.map((id) => el('span', { class: 'source-tag', title: id, text: prettify(id) })))
        : null)));
    const parts = [];
    if (s.engine === 'claude') parts.push('Claude planned the structure, harmony and instrumentation; our composer wrote every note.');
    else if (s.engine) parts.push('Planned and written by the built-in composer (no API key was used).');
    parts.push('Sources are entries in the production knowledge base.');
    const t = s.timings || {};
    if (Number.isFinite(t.total)) {
      parts.push(`Made in ${t.total.toFixed(1)} s${Number.isFinite(t.rendering) ? `, ${t.rendering.toFixed(1)} s of it rendering audio` : ''}${s.report && s.report.quality ? ` at ${s.report.quality} quality` : ''}.`);
    }
    $('how-meta').textContent = parts.join(' ');
  }

  // ---------------------------------------------------------------------------------------
  // Canvas drawing (HiDPI): piano roll, loudness curve, band bars
  // ---------------------------------------------------------------------------------------

  /** Size a canvas for its CSS box and the screen's pixel ratio; returns a 2D context in CSS px. */
  function fitCanvas(canvas, cssHeight) {
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const w = Math.max(1, canvas.clientWidth);
    const h = cssHeight || Math.max(1, canvas.clientHeight);
    if (cssHeight) canvas.style.height = `${h}px`;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h, dpr };
  }

  /** A canvas whose static picture is cached, so the playhead redraws cheaply. */
  function layered(canvas, cssHeight, paint) {
    const { ctx, w, h, dpr } = fitCanvas(canvas, cssHeight);
    const cache = document.createElement('canvas');
    cache.width = canvas.width;
    cache.height = canvas.height;
    const cctx = cache.getContext('2d');
    cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const layout = paint(cctx, w, h);
    const restore = () => {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(cache, 0, 0);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    restore();
    return { ctx, w, h, layout, restore };
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  // --- piano roll ---

  function rollLanes(score, mini) {
    return orderedTracks(score).map((t) => ({
      track: t,
      tonal: TONAL.has(t.role),
      h: TONAL.has(t.role) ? (mini ? 9 : 46) : (mini ? 4 : 20),
    }));
  }

  function rollHeight(score, mini) {
    const header = mini ? 0 : 30;
    const gap = mini ? 1 : 3;
    const lanes = rollLanes(score, mini);
    return header + lanes.reduce((a, l) => a + l.h + gap, 0) + (mini ? 2 : 8);
  }

  /** Paint the whole roll; returns the beat <-> x mapping. */
  function paintRoll(ctx, w, h, score, opts) {
    const mini = !!opts.mini;
    const narrow = !mini && w < 560;
    const gutter = mini ? 0 : narrow ? 66 : 92;
    const header = mini ? 0 : 30;
    const gap = mini ? 1 : 3;
    const x0 = gutter + (mini ? 2 : 6);
    const x1 = w - (mini ? 2 : 8);
    const beats = score.total_beats || 1;
    const bx = (b) => x0 + (b / beats) * (x1 - x0);
    const text = cssVar('--text');
    const text3 = cssVar('--text-3');
    const line = cssVar('--line');
    const panel2 = cssVar('--panel-2');
    ctx.clearRect(0, 0, w, h);
    ctx.font = `500 ${narrow ? 11 : 12}px ${cssVar('--font')}`;
    ctx.textBaseline = 'middle';

    // sections: bands on top and faint columns behind the lanes
    let at = 0;
    (score.sections || []).forEach((sec, i) => {
      const from = bx(at);
      const len = sec.bars * 4;
      const to = bx(at + len);
      if (i % 2 === 1) {
        ctx.fillStyle = panel2;
        ctx.fillRect(from, header, to - from, h - header);
      }
      if (!mini) {
        ctx.fillStyle = panel2;
        roundRect(ctx, from + 1, 3, Math.max(1, to - from - 2), header - 8, 5);
        ctx.fill();
        // energy: a thin bar at the bottom of the band
        ctx.fillStyle = cssVar('--accent-text');
        ctx.globalAlpha = 0.25 + 0.75 * (sec.energy || 0);
        ctx.fillRect(from + 3, header - 8, Math.max(1, (to - from - 6) * (sec.energy || 0)), 2);
        ctx.globalAlpha = 1;
        const label = prettify(sec.name);
        if (to - from > 26) {
          ctx.fillStyle = text;
          ctx.save();
          ctx.beginPath();
          ctx.rect(from + 4, 0, to - from - 8, header);
          ctx.clip();
          ctx.fillText(label, from + 7, (header - 6) / 2 + 1);
          ctx.restore();
        }
      }
      at += len;
    });

    // bar lines
    ctx.fillStyle = line;
    for (let b = 0; b <= beats; b += 4) ctx.fillRect(Math.round(bx(b)), header, 1, h - header);

    // lanes
    let y = header + gap;
    for (const lane of rollLanes(score, mini)) {
      const t = lane.track;
      const color = trackColor(t.role);
      const dim = opts.silent && opts.silent(t.id);
      ctx.globalAlpha = dim ? 0.22 : 1;
      const notes = t.notes || [];
      if (lane.tonal) {
        let lo = Infinity;
        let hi = -Infinity;
        for (const n of notes) { lo = Math.min(lo, n.pitch); hi = Math.max(hi, n.pitch); }
        if (lo > hi) { lo = 60; hi = 72; }
        lo -= 1; hi += 1;
        const rows = hi - lo + 1;
        const nh = Math.max(mini ? 1 : 2, Math.min(6, (lane.h - 4) / rows));
        ctx.fillStyle = color;
        for (const n of notes) {
          const nx = bx(n.start);
          const nw = Math.max(mini ? 1 : 2, bx(n.start + n.dur) - nx - 0.5);
          const ny = y + 2 + ((hi - n.pitch) / rows) * (lane.h - 4);
          ctx.globalAlpha = (dim ? 0.22 : 1) * (0.45 + 0.55 * (n.vel ?? 0.8));
          ctx.fillRect(nx, ny, nw, nh);
        }
      } else {
        ctx.fillStyle = color;
        for (const n of notes) {
          const nx = bx(n.start);
          ctx.globalAlpha = (dim ? 0.22 : 1) * (0.35 + 0.65 * (n.vel ?? 0.8));
          ctx.fillRect(nx, y + 1, Math.max(mini ? 1 : 2, Math.min(4, bx(n.start + n.dur) - nx)), lane.h - 2);
        }
      }
      ctx.globalAlpha = 1;
      if (!mini) {
        // lane label in the gutter, with the track colour beside it
        ctx.fillStyle = color;
        ctx.fillRect(0, y + 1, 3, lane.h - 2);
        ctx.fillStyle = dim ? text3 : text;
        ctx.fillText(prettify(t.id), narrow ? 7 : 10, y + lane.h / 2, gutter - (narrow ? 9 : 14));
      }
      y += lane.h + gap;
    }
    return { x0, x1, beats, header };
  }

  let roll = null; // {ctx, layout, restore}

  function drawRoll() {
    const canvas = $('roll');
    if (!song || !song.score || $('result').hidden) return;
    const silent = player.source === 'stems' ? (id) => !player.audible(id) : null;
    roll = layered(canvas, rollHeight(song.score, false),
      (ctx, cw, ch) => paintRoll(ctx, cw, ch, song.score, { silent }));
    const lanes = orderedTracks(song.score).map((t) => prettify(t.id)).join(', ');
    const sections = (song.score.sections || []).map((s) => `${s.name} (${s.bars} bars)`).join(', ');
    canvas.setAttribute('aria-label', `Piano roll. Tracks: ${lanes}. Sections: ${sections}.`);
    drawPlayheads(player.position());
  }

  function drawPlayheads(t) {
    if (!song) return;
    if (roll && song.score) {
      roll.restore();
      const { x0, x1, beats, header } = roll.layout;
      const beat = (t * song.score.bpm) / 60;
      const x = x0 + Math.min(1, beat / beats) * (x1 - x0);
      const c = roll.ctx;
      c.fillStyle = cssVar('--playhead');
      c.fillRect(Math.round(x) - 1, header, 2, roll.h - header);
      c.beginPath();
      c.moveTo(x - 5, header - 4);
      c.lineTo(x + 5, header - 4);
      c.lineTo(x, header + 2);
      c.closePath();
      c.fill();
    }
    if (loud) paintLoudOverlay(t);
  }

  $('roll').addEventListener('click', (e) => {
    if (!roll || !song) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const { x0, x1, beats } = roll.layout;
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - x0) / (x1 - x0)));
    player.seek(((frac * beats) * 60) / song.score.bpm);
  });

  // --- short-term loudness, before and after ---

  let loud = null; // {ctx, layout, restore}
  let loudHover = null; // seconds under the pointer

  /** Seconds between time labels: the smallest round step that keeps them `minPx` apart. */
  function niceStep(span, widthPx, minPx) {
    const steps = [5, 10, 15, 30, 60, 120];
    return steps.find((st) => (st / span) * widthPx >= minPx) || 120;
  }

  function paintLoud(ctx, w, h, m, target, length) {
    const narrow = w < 420;
    const x0 = narrow ? 36 : 44;
    const x1 = w - 10;
    const y0 = 26;
    const y1 = h - 26;
    const before = m.before.short_term || [];
    const after = m.after.short_term || [];
    const valid = [...before, ...after].filter((v) => Number.isFinite(v) && v > -69);
    const hiV = Math.max(target, ...valid);
    const loV = valid.length ? Math.min(...valid) : target - 18;
    const yMax = Math.ceil((hiV + 1) / 6) * 6;
    const yMin = Math.max(yMax - 48, Math.floor((loV - 1) / 6) * 6);
    const tMax = Math.max(length || 0, before.length + 2, after.length + 2, 1);
    const x = (t) => x0 + (t / tMax) * (x1 - x0);
    const y = (v) => y1 - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * (y1 - y0);
    const text2 = cssVar('--text-2');
    const text3 = cssVar('--text-3');
    const line = cssVar('--line');
    ctx.clearRect(0, 0, w, h);
    ctx.font = `500 12px ${cssVar('--mono')}`;
    // y grid and labels (LUFS)
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let v = yMin; v <= yMax; v += 6) {
      ctx.fillStyle = line;
      ctx.fillRect(x0, Math.round(y(v)), x1 - x0, 1);
      ctx.fillStyle = text3;
      ctx.fillText(fmtDb(v, 0), x0 - 6, y(v));
    }
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = text2;
    ctx.fillText('LUFS', 2, 11);
    // x ticks (time)
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const step = niceStep(tMax, x1 - x0, 46);
    for (let t = 0; t <= tMax; t += step) {
      ctx.fillStyle = text3;
      ctx.fillText(fmtTime(t), Math.min(x1 - 14, Math.max(x0 + 14, x(t))), y1 + 8);
    }
    // target
    ctx.strokeStyle = cssVar('--target');
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(x0, y(target));
    ctx.lineTo(x1, y(target));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = text2;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText(`target ${fmtDb(target, 0)}`, x1, y(target) - 3);
    // curves: each value is a 3 s window starting at i seconds, drawn at its centre
    const curve = (values, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      values.forEach((v, i) => {
        const px = x(i + 1.5);
        const py = y(v);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    };
    curve(before, cssVar('--before'));
    curve(after, cssVar('--after'));
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    return { x0, x1, y0, y1, tMax, x, y, before, after };
  }

  function paintLoudOverlay(t) {
    loud.restore();
    const c = loud.ctx;
    const L = loud.layout;
    if (song && player.song === song && (player.playing || t > 0)) {
      c.fillStyle = cssVar('--text-3');
      c.globalAlpha = 0.6;
      c.fillRect(Math.round(L.x(Math.min(t, L.tMax))), L.y0, 1, L.y1 - L.y0);
      c.globalAlpha = 1;
    }
    if (loudHover === null) return;
    const i = Math.max(0, Math.min(L.after.length - 1, Math.round(loudHover - 1.5)));
    const hx = L.x(i + 1.5);
    c.fillStyle = cssVar('--text-2');
    c.fillRect(Math.round(hx), L.y0, 1, L.y1 - L.y0);
    for (const [vals, color] of [[L.before, cssVar('--before')], [L.after, cssVar('--after')]]) {
      if (!Number.isFinite(vals[i])) continue;
      c.fillStyle = color;
      c.strokeStyle = cssVar('--inset');
      c.lineWidth = 2;
      c.beginPath();
      c.arc(hx, L.y(vals[i]), 4.5, 0, Math.PI * 2);
      c.fill();
      c.stroke();
    }
    const lines = [fmtTime(i + 1.5), `Before ${fmtDb(L.before[i])} LUFS`, `After  ${fmtDb(L.after[i])} LUFS`];
    c.font = `500 12px ${cssVar('--mono')}`;
    const bw = Math.max(...lines.map((s) => c.measureText(s).width)) + 16;
    const bh = lines.length * 17 + 10;
    let bx = hx + 10;
    if (bx + bw > L.x1) bx = hx - 10 - bw;
    c.fillStyle = cssVar('--panel');
    c.strokeStyle = cssVar('--line-strong');
    c.lineWidth = 1;
    roundRect(c, bx, L.y0, bw, bh, 6);
    c.fill();
    c.stroke();
    c.fillStyle = cssVar('--text');
    c.textBaseline = 'top';
    lines.forEach((s, k) => c.fillText(s, bx + 8, L.y0 + 7 + k * 17));
    c.textBaseline = 'alphabetic';
  }

  function drawLoud() {
    const m = song && song.report && song.report.master;
    if (!m || $('master').hidden) { loud = null; return; }
    const target = lufsTarget(song);
    loud = layered($('loud-chart'), 0, (ctx, w, h) => paintLoud(ctx, w, h, m, target, player.duration() || song.length));
    paintLoudOverlay(player.position());
  }

  const loudCanvas = $('loud-chart');
  loudCanvas.addEventListener('pointermove', (e) => {
    if (!loud) return;
    const rect = loudCanvas.getBoundingClientRect();
    const L = loud.layout;
    const frac = (e.clientX - rect.left - L.x0) / (L.x1 - L.x0);
    loudHover = frac < 0 || frac > 1 ? null : frac * L.tMax;
    paintLoudOverlay(player.position());
  });
  loudCanvas.addEventListener('pointerleave', () => {
    loudHover = null;
    if (loud) paintLoudOverlay(player.position());
  });

  // --- tonal balance: five bands, before and after ---

  let bandsLayer = null;
  let bandHover = null;

  function paintBands(ctx, w, h, m) {
    const x0 = 40;
    const x1 = w - 6;
    const y0 = 30;
    const y1 = h - 42;
    const vals = BANDS.flatMap(([k]) => [m.before.bands[k], m.after.bands[k]]).filter(Number.isFinite);
    const yMax = 0;
    const yMin = Math.max(-60, Math.floor((Math.min(...vals) - 3) / 6) * 6);
    const y = (v) => y1 - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * (y1 - y0);
    const text2 = cssVar('--text-2');
    const text3 = cssVar('--text-3');
    ctx.clearRect(0, 0, w, h);
    ctx.font = `500 12px ${cssVar('--mono')}`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let v = yMin; v <= yMax; v += 6) {
      ctx.fillStyle = cssVar('--line');
      ctx.fillRect(x0, Math.round(y(v)), x1 - x0, 1);
      ctx.fillStyle = text3;
      ctx.fillText(fmtDb(v, 0), x0 - 6, y(v));
    }
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = text2;
    ctx.fillText('dB', 2, 11);
    const gw = (x1 - x0) / BANDS.length;
    const bw = Math.max(6, Math.min(26, gw * 0.3));
    const groups = [];
    BANDS.forEach(([k, name, hz], i) => {
      const cx = x0 + gw * (i + 0.5);
      const bars = [[m.before.bands[k], cssVar('--before'), cx - bw - 1], [m.after.bands[k], cssVar('--after'), cx + 1]];
      for (const [v, color, bx] of bars) {
        const top = y(v);
        ctx.fillStyle = color;
        ctx.beginPath();
        const r = Math.min(4, (y1 - top) / 2);
        ctx.moveTo(bx, y1);
        ctx.lineTo(bx, top + r);
        ctx.arcTo(bx, top, bx + r, top, r);
        ctx.lineTo(bx + bw - r, top);
        ctx.arcTo(bx + bw, top, bx + bw, top + r, r);
        ctx.lineTo(bx + bw, y1);
        ctx.closePath();
        ctx.fill();
      }
      // what the master did to this band, above the pair
      const delta = m.after.bands[k] - m.before.bands[k];
      ctx.fillStyle = text2;
      ctx.textAlign = 'center';
      ctx.fillText(fmtDb(delta), cx, Math.min(y(m.before.bands[k]), y(m.after.bands[k])) - 6);
      ctx.font = `600 12px ${cssVar('--font')}`;
      ctx.fillStyle = cssVar('--text');
      ctx.fillText(name, cx, y1 + 16);
      ctx.font = `500 11px ${cssVar('--font')}`;
      ctx.fillStyle = text3;
      if (ctx.measureText(hz).width < gw - 6) ctx.fillText(hz, cx, y1 + 31);
      ctx.font = `500 12px ${cssVar('--mono')}`;
      groups.push({ from: cx - gw / 2, to: cx + gw / 2, name, hz, k });
    });
    ctx.textAlign = 'left';
    return { groups, y0, y1 };
  }

  function paintBandOverlay() {
    bandsLayer.restore();
    if (bandHover === null) return;
    const g = bandsLayer.layout.groups[bandHover];
    const m = song.report.master;
    const c = bandsLayer.ctx;
    const label = `${g.name}: ${fmtDb(m.before.bands[g.k])} → ${fmtDb(m.after.bands[g.k])} dB`;
    c.font = `500 12px ${cssVar('--mono')}`;
    const tw = c.measureText(label).width + 14;
    const bx = Math.max(2, Math.min(bandsLayer.w - tw - 2, (g.from + g.to) / 2 - tw / 2));
    c.fillStyle = cssVar('--panel');
    c.strokeStyle = cssVar('--line-strong');
    roundRect(c, bx, 0, tw, 20, 5);
    c.fill();
    c.stroke();
    c.fillStyle = cssVar('--text');
    c.textBaseline = 'middle';
    c.fillText(label, bx + 7, 10);
    c.textBaseline = 'alphabetic';
  }

  function drawBands() {
    const m = song && song.report && song.report.master;
    if (!m || $('master').hidden) { bandsLayer = null; return; }
    bandsLayer = layered($('band-chart'), 0, (ctx, w, h) => paintBands(ctx, w, h, m));
    paintBandOverlay();
  }

  const bandCanvas = $('band-chart');
  bandCanvas.addEventListener('pointermove', (e) => {
    if (!bandsLayer) return;
    const x = e.clientX - bandCanvas.getBoundingClientRect().left;
    const i = bandsLayer.layout.groups.findIndex((g) => x >= g.from && x < g.to);
    bandHover = i < 0 ? null : i;
    paintBandOverlay();
  });
  bandCanvas.addEventListener('pointerleave', () => {
    bandHover = null;
    if (bandsLayer) paintBandOverlay();
  });

  // --- redraw on resize and theme change ---

  function layoutCharts() {
    if (song && !$('result').hidden) {
      drawRoll();
      drawLoud();
      drawBands();
    }
    drawDemoThumbs();
  }

  let resizeFrame = 0;
  let lastWidth = 0;
  new ResizeObserver(() => {
    const width = document.documentElement.clientWidth;
    if (width === lastWidth) return;
    lastWidth = width;
    cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(layoutCharts);
  }).observe(document.body);
  colorScheme.addEventListener('change', () => {
    if (song) renderMixer(song);
    layoutCharts();
  });

  // ---------------------------------------------------------------------------------------
  // Demos
  // ---------------------------------------------------------------------------------------

  const demoThumbs = []; // [{canvas, score}]

  function drawDemoThumbs() {
    for (const d of demoThumbs) {
      if (!d.score || !d.canvas.isConnected || $('demos').hidden) continue;
      const { ctx, w, h } = fitCanvas(d.canvas, 64);
      paintRoll(ctx, w, h, d.score, { mini: true });
    }
  }

  async function openDemo(d, thumb) {
    try {
      const score = thumb.score || (d.score ? await getJSON(d.score) : null);
      const report = d.report ? await getJSON(d.report) : null;
      showSong({
        kind: 'demo',
        id: d.id,
        title: d.title,
        brief: d.brief || null,
        score,
        report,
        notes: [],
        engine: d.plan_engine || null,
        timings: {},
        stems: [],
        urls: { mp3: d.mp3, wav: d.wav || null, premaster: d.premaster || null },
        stemUrl: () => '',
        length: songLength(score),
        canRetake: false,
      });
    } catch (err) {
      showProblem(`This demo couldn't be opened. ${humanError(err)}`, false);
    }
  }

  async function loadDemos() {
    let list = [];
    try { list = await getJSON('/demos'); } catch (_) { list = []; }
    list = Array.isArray(list) ? list.filter((d) => d && d.mp3) : [];
    $('demos-empty').hidden = list.length > 0;
    const ul = $('demo-list');
    ul.hidden = !list.length;
    ul.replaceChildren();
    for (const d of list) {
      const title = d.title || prettify(d.id || 'Demo');
      const canvas = el('canvas', { 'aria-hidden': 'true' });
      const thumb = { canvas, score: null };
      demoThumbs.push(thumb);
      const meta = [d.genre ? genreName(d.genre) : null, d.bpm ? `${Math.round(d.bpm)} BPM` : null, d.key || null]
        .filter(Boolean).join(' · ');
      ul.append(el('li', { class: 'demo' },
        d.score ? canvas : null,
        el('p', { class: 'demo-title', text: title }),
        meta ? el('p', { class: 'demo-meta', text: meta }) : null,
        el('button', { type: 'button', class: 'btn btn-ghost', text: 'Listen and explore',
          'aria-label': `Listen to ${title} and explore it`, onclick: () => openDemo(d, thumb) })));
      if (d.score) {
        getJSON(d.score).then((score) => { thumb.score = score; drawDemoThumbs(); }).catch(() => canvas.remove());
      }
    }
  }

  // ---------------------------------------------------------------------------------------
  // Start
  // ---------------------------------------------------------------------------------------

  loadHealth();
  loadGenres().then(() => {
    loadDemos();
    // A job link (#job=<id>) resumes following that job; an expired one says so
    const m = window.location.hash.match(/^#job=([A-Za-z0-9_-]{1,64})$/);
    if (m) {
      setBusy(true);
      showProgress();
      followJob(m[1]);
    }
  });
})();
