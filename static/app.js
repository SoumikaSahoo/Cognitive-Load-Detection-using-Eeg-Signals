const input = document.querySelector('#file-input');
const analyzeButton = document.querySelector('#analyze-btn');
const dropzone = document.querySelector('#dropzone');
const themeToggle = document.querySelector('#theme-toggle');
const tableBody = document.querySelector('#window-rows');

let selectedRecording = null;
let lastResult = null;
let maxUploadBytes = 20 * 1024 * 1024;
let currentPage = 0;
let sortKey = 'window_number';
let sortDirection = 1;

const savedTheme = localStorage.getItem('mindwave-theme');
const initialTheme = savedTheme || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const dark = theme === 'dark';
  themeToggle.setAttribute('aria-pressed', String(dark));
  themeToggle.setAttribute('aria-label', `Switch to ${dark ? 'light' : 'dark'} theme`);
  themeToggle.querySelector('.theme-icon').textContent = dark ? '☀' : '☾';
  themeToggle.querySelector('.theme-label').textContent = dark ? 'Light mode' : 'Dark mode';
  document.querySelector('meta[name="theme-color"]').content = dark ? '#11151f' : '#f7f8fb';
  if (lastResult) drawChart(lastResult.window_analysis);
}
setTheme(initialTheme);
themeToggle.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  setTheme(next);
  localStorage.setItem('mindwave-theme', next);
});

input.addEventListener('change', () => {
  selectedRecording = input.files[0] || null;
  currentPage = 0;
  updateSelectedFile();
});

function updateSelectedFile() {
  document.querySelector('#file-label').textContent = selectedRecording?.name || 'Drop your EEG file here';
  const tooLarge = !!selectedRecording && selectedRecording.size > maxUploadBytes;
  analyzeButton.disabled = !selectedRecording || tooLarge;
  const edf = selectedRecording?.name.toLowerCase().endsWith('.edf');
  document.querySelector('#sample-rate').disabled = !!edf;
  const datasetSelect = document.querySelector('#dataset-select');
  if (datasetSelect.value === 'auto') datasetSelect.title = edf ? 'EDF recordings are analyzed as EEGMAT' : 'CSV recordings are analyzed as SAM40';
  document.querySelector('#upload-meta').hidden = !selectedRecording || tooLarge;
  if (selectedRecording && !tooLarge) {
    document.querySelector('#upload-meta').textContent = `${selectedRecording.name} · ${(selectedRecording.size / 1024 / 1024).toFixed(2)} MB · ${edf ? 'EEGMAT EDF; sample rate read from header' : `CSV · ${document.querySelector('#sample-rate').value} Hz`}`;
  }
  if (tooLarge) showError(`This deployment accepts recordings up to ${(maxUploadBytes / 1024 / 1024).toFixed(1)} MB.`);
  else hideError();
}

for (const eventName of ['dragenter', 'dragover']) dropzone.addEventListener(eventName, event => {
  event.preventDefault();
  dropzone.classList.add('drag');
});
for (const eventName of ['dragleave', 'drop']) dropzone.addEventListener(eventName, event => {
  event.preventDefault();
  dropzone.classList.remove('drag');
});
dropzone.addEventListener('drop', event => {
  const file = event.dataTransfer.files[0];
  if (file && /\.(csv|edf)$/i.test(file.name)) {
    selectedRecording = file;
    currentPage = 0;
    updateSelectedFile();
  } else showError('Choose a SAM40 CSV or EEGMAT EDF recording.');
});

analyzeButton.addEventListener('click', async () => {
  if (!selectedRecording) return;
  analyzeButton.disabled = true;
  document.querySelector('#progress').hidden = false;
  document.querySelector('#progress').setAttribute('aria-busy', 'true');
  hideError();
  const form = new FormData();
  form.append('file', selectedRecording);
  const params = new URLSearchParams({
    sample_rate: document.querySelector('#sample-rate').value,
    dataset: document.querySelector('#dataset-select').value,
  });
  try {
    const response = await fetch(`/api/analyze?${params}`, { method: 'POST', body: form });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Analysis failed.');
    lastResult = data;
    currentPage = 0;
    renderAnalysis(data);
  } catch (error) {
    showError(error.message || 'Could not reach the analysis service. Check that the backend is running.');
  } finally {
    analyzeButton.disabled = !selectedRecording || selectedRecording.size > maxUploadBytes;
    document.querySelector('#progress').hidden = true;
    document.querySelector('#progress').removeAttribute('aria-busy');
  }
});

document.querySelector('#sample-rate').addEventListener('change', updateSelectedFile);
document.querySelector('#dataset-select').addEventListener('change', updateSelectedFile);
document.querySelector('#chart-metric').addEventListener('change', () => {
  if (lastResult) drawChart(lastResult.window_analysis);
});
document.querySelector('#level-filter').addEventListener('change', () => { currentPage = 0; renderTable(); });
document.querySelector('#page-size').addEventListener('change', () => { currentPage = 0; renderTable(); });
document.querySelector('#prev-page').addEventListener('click', () => { currentPage = Math.max(0, currentPage - 1); renderTable(); });
document.querySelector('#next-page').addEventListener('click', () => { currentPage += 1; renderTable(); });
document.querySelectorAll('.table-panel th').forEach((heading, index) => {
  const keys = ['window_number', 'start_seconds', 'end_seconds', 'theta_power', 'alpha_power', 'beta_power', 'theta_alpha', 'beta_alpha', 'proxy_score', 'relative_level', 'artifact_flag'];
  heading.tabIndex = 0;
  heading.setAttribute('role', 'button');
  heading.setAttribute('aria-label', `Sort by ${heading.textContent.trim()}`);
  const sort = () => {
    const key = keys[index];
    sortDirection = sortKey === key ? -sortDirection : 1;
    sortKey = key;
    currentPage = 0;
    renderTable();
  };
  heading.addEventListener('click', sort);
  heading.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); sort(); } });
});

function showError(message) {
  const element = document.querySelector('#error');
  element.textContent = message;
  element.hidden = false;
}
function hideError() { document.querySelector('#error').hidden = true; }
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));
}
function formatTime(seconds) {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60).toString().padStart(2, '0')}:${(whole % 60).toString().padStart(2, '0')}.${Math.round((seconds - whole) * 10)}`;
}
function formatNumber(value, digits = 3) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return '—';
  return numeric !== 0 && Math.abs(numeric) < 0.001 ? numeric.toExponential(2) : numeric.toFixed(digits);
}
function badgeClass(level) { return level === 'High' ? 'high' : level === 'Elevated' ? 'elevated' : 'baseline'; }

function renderAnalysis(data) {
  const recording = data.recording;
  const analysis = data.analysis;
  const windows = data.window_analysis || [];
  document.querySelector('#session-tag').textContent = recording.filename;
  document.querySelector('#avg-score').innerHTML = `${formatNumber(analysis.average_proxy_score, 1)}<small>/100</small>`;
  document.querySelector('#score-foot').textContent = 'Exploratory relative signal index · not a model prediction';
  const stress = analysis.exploratory_stress_indicator;
  const stressAnswer = document.querySelector('#stress-answer');
  const stressResult = stress?.result === 'Yes' || stress?.result === 'No' ? stress.result : 'Unavailable';
  stressAnswer.textContent = stressResult;
  stressAnswer.dataset.state = stressResult.toLowerCase();
  document.querySelector('#stress-detail').textContent = stress
    ? `${stress.high_proxy_windows} of ${stress.total_windows} windows reached the relative High proxy band (score ≥65).`
    : 'The server did not return a stress signal flag for this recording.';
  document.querySelector('#window-count-card').textContent = analysis.window_count;
  document.querySelector('#window-foot').textContent = `${analysis.window_seconds}s windows · ${analysis.overlap_fraction * 100}% overlap`;
  document.querySelector('#duration').innerHTML = `${(recording.duration_seconds / 60).toFixed(1)}<small>min</small>`;
  document.querySelector('#channels').textContent = recording.channels;
  document.querySelector('#theta-ratio').textContent = formatNumber(analysis.mean_theta_alpha, 4);
  document.querySelector('#beta-ratio').textContent = formatNumber(analysis.mean_beta_alpha, 4);
  document.querySelector('#artifact-count').textContent = analysis.artifact_windows;
  document.querySelector('#insight-text').textContent = `${data.dataset.name} · ${analysis.score_definition}`;
  document.querySelector('#units-note').textContent = `Input signal units: ${recording.signal_units}. Band powers use squared input units; ratios are unitless.`;
  document.querySelector('#chart-empty').hidden = windows.length > 0;
  document.querySelector('#window-count').textContent = `${analysis.window_count} WINDOWS`;
  document.querySelector('#window-description').textContent = `${analysis.window_seconds}s signal windows · ${analysis.overlap_fraction * 100}% overlap · Butterworth 0.5–30 Hz`;
  document.querySelector('#chart-metric').value = 'proxy_score';
  document.querySelector('#chart-subtitle').textContent = `${data.dataset.name} · relative proxy, centered within this recording`;
  if (data.warnings?.length) {
    const warningText = data.warnings.join(' ');
    document.querySelector('#insight-text').textContent += ` ${warningText}`;
  }
  renderTable();
  drawChart(windows);
}

function filteredRows() {
  if (!lastResult) return [];
  const filter = document.querySelector('#level-filter').value;
  let rows = [...lastResult.window_analysis];
  if (filter === 'artifact') rows = rows.filter(row => row.artifact_flag);
  else if (filter !== 'all') rows = rows.filter(row => row.relative_level === filter);
  return rows.sort((a, b) => {
    const av = a[sortKey];
    const bv = b[sortKey];
    if (typeof av === 'number' && typeof bv === 'number') return (av - bv) * sortDirection;
    return String(av).localeCompare(String(bv)) * sortDirection;
  });
}

function renderTable() {
  const rows = filteredRows();
  const pageSize = Number(document.querySelector('#page-size').value);
  const pageCount = Math.max(1, Math.ceil(rows.length / pageSize));
  currentPage = Math.min(currentPage, pageCount - 1);
  const visible = rows.slice(currentPage * pageSize, (currentPage + 1) * pageSize);
  document.querySelector('#page-summary').textContent = rows.length
    ? `Showing ${currentPage * pageSize + 1}–${Math.min((currentPage + 1) * pageSize, rows.length)} of ${rows.length}`
    : (lastResult ? 'No windows match this filter' : 'No analysis yet');
  document.querySelector('#prev-page').disabled = currentPage === 0;
  document.querySelector('#next-page').disabled = currentPage + 1 >= pageCount;
  if (!visible.length) {
    tableBody.innerHTML = `<tr><td colspan="12" class="table-empty">${lastResult ? 'No windows match this filter' : 'Your analysis will appear here'}</td></tr>`;
    return;
  }
  tableBody.innerHTML = visible.map(row => `<tr>
    <td>${row.window_number}</td><td>${formatTime(row.start_seconds)}</td><td>${formatTime(row.end_seconds)}</td>
    <td>${formatNumber(row.theta_power, 4)}</td><td>${formatNumber(row.alpha_power, 4)}</td><td>${formatNumber(row.beta_power, 4)}</td>
    <td>${formatNumber(row.theta_alpha, 3)}</td><td>${formatNumber(row.beta_alpha, 3)}</td>
    <td class="score-cell">${formatNumber(row.proxy_score, 1)}</td><td><span class="badge ${badgeClass(row.relative_level)}">${escapeHtml(row.relative_level)}</span></td>
    <td class="${row.artifact_flag ? 'quality-flag' : 'quality-ok'}">${row.artifact_flag ? 'Review' : 'OK'}</td>
  </tr>`).join('');
}

function drawChart(rows) {
  const canvas = document.querySelector('#chart');
  const box = canvas.getBoundingClientRect();
  if (!box.width || !box.height) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(box.width * scale);
  canvas.height = Math.round(box.height * scale);
  const context = canvas.getContext('2d');
  context.setTransform(scale, 0, 0, scale, 0, 0);
  const width = box.width, height = box.height;
  const pad = { left: 40, right: 12, top: 12, bottom: 20 };
  const metric = document.querySelector('#chart-metric').value;
  const labels = { proxy_score: 'Proxy score / 100', theta_power: 'Theta power', alpha_power: 'Alpha power', beta_power: 'Beta power', theta_alpha: 'Theta / Alpha ratio', beta_alpha: 'Beta / Alpha ratio' };
  const values = rows.map(row => Number(row[metric])).filter(Number.isFinite);
  document.querySelector('#chart-subtitle').textContent = labels[metric] || 'Measurement over time';
  context.font = '9px DM Sans';
  context.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--line').trim() || '#ececf2';
  context.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--muted').trim() || '#86899a';
  context.lineWidth = 1;
  if (!values.length) return;
  let min = metric === 'proxy_score' ? 0 : Math.min(...values);
  let max = metric === 'proxy_score' ? 100 : Math.max(...values);
  if (max === min) max = min + 1;
  const range = max - min;
  if (metric !== 'proxy_score') { min = Math.max(0, min - range * 0.08); max += range * 0.08; }
  for (let tick = 0; tick <= 4; tick += 1) {
    const fraction = tick / 4;
    const y = pad.top + (height - pad.top - pad.bottom) * fraction;
    const value = max - (max - min) * fraction;
    context.beginPath(); context.moveTo(pad.left, y); context.lineTo(width - pad.right, y); context.stroke();
    context.fillText(metric === 'proxy_score' ? String(Math.round(value)) : Number(value).toExponential(1), 2, y + 3);
  }
  if (values.length < 2) return;
  const xSpan = width - pad.left - pad.right;
  const ySpan = height - pad.top - pad.bottom;
  const points = rows.map((row, index) => ({
    x: pad.left + xSpan * index / (rows.length - 1),
    y: pad.top + ySpan * (1 - (Number(row[metric]) - min) / (max - min)),
  }));
  const gradient = context.createLinearGradient(0, pad.top, 0, height);
  gradient.addColorStop(0, 'rgba(121,104,219,.18)'); gradient.addColorStop(1, 'rgba(121,104,219,0)');
  context.beginPath(); context.moveTo(points[0].x, height - pad.bottom);
  points.forEach(point => context.lineTo(point.x, point.y));
  context.lineTo(points.at(-1).x, height - pad.bottom); context.closePath();
  context.fillStyle = gradient; context.fill();
  context.beginPath(); points.forEach((point, index) => index ? context.lineTo(point.x, point.y) : context.moveTo(point.x, point.y));
  context.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--purple').trim() || '#7968db';
  context.lineWidth = 2; context.lineJoin = 'round'; context.stroke();
}

window.addEventListener('resize', () => { if (lastResult) drawChart(lastResult.window_analysis); });
fetch('/api/health').then(async response => {
  if (!response.ok) throw new Error('API unavailable');
  const health = await response.json();
  document.querySelector('.api-status').innerHTML = '<i></i> API connected';
  document.querySelector('.side-bottom b').textContent = health.platform === 'vercel' ? 'Hosted analysis' : 'Analysis service';
  document.querySelector('.side-bottom small').textContent = 'Signal analysis ready';
  maxUploadBytes = health.max_upload_bytes || maxUploadBytes;
  document.querySelector('#upload-limit').textContent = `CSV OR EDF · UP TO ${(maxUploadBytes / 1024 / 1024).toFixed(1)} MB`;
  updateSelectedFile();
}).catch(() => {
  document.querySelector('.api-status').innerHTML = '<i style="background:#d99158"></i> API unavailable';
  document.querySelector('.side-bottom b').textContent = 'API unavailable';
  document.querySelector('.side-bottom small').textContent = 'Start the analysis backend';
});

