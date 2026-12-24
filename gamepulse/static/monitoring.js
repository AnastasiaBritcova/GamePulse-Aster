'use strict';

(() => {
  const get = id => document.getElementById(id);
  const dialog = get('monitor');
  const fmt = new Intl.NumberFormat('ru-RU', {minimumFractionDigits:6, maximumFractionDigits:6});
  const score = new Intl.NumberFormat('ru-RU', {minimumFractionDigits:3, maximumFractionDigits:3});
  const timing = new Intl.NumberFormat('ru-RU', {maximumFractionDigits:2});
  let phase = 'normal', report, timer, pending;

  const tabs = [...dialog.querySelectorAll('[role="tab"]')];
  function selectTab(selected) {
    for (const tab of tabs) {
      const active = tab === selected;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      get(tab.getAttribute('aria-controls')).hidden = !active;
    }
    dialog.scrollTop = 0;
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', event => {
      const next = {ArrowRight:i+1, ArrowLeft:i-1, Home:0, End:tabs.length-1}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      const target = tabs[(next + tabs.length) % tabs.length];
      selectTab(target);
      target.focus();
    });
  });

  function showQuality() {
    const q = report.quality;
    const sample = q[phase];
    const alert = sample.status === 'alert';
    const restored = phase === 'restored';
    const max = Math.max(.30, q.degraded.brier*1.1, sample.brier, q.limit*1.15);
    dialog.dataset.state = alert ? 'alert' : 'ok';
    get('windowLabel').textContent = 'Симуляция · '+sample.n+' игроков из тестовой выборки';
    get('currentBrier').textContent = score.format(sample.brier);
    get('monitorLimit').textContent = score.format(q.limit);
    get('monitorBaseline').textContent = fmt.format(sample.baseline);
    get('qualityPrecision').textContent = 'Точная ошибка '+fmt.format(sample.brier)+
      ' при пороге '+fmt.format(q.limit)+'. Данные синтетические.';
    get('monitorFill').style.width = 100*sample.brier/max+'%';
    get('monitorMarker').style.left = 100*q.limit/max+'%';
    get('scenarioTitle').textContent = alert ? 'Ошибка выросла' :
      restored ? 'Качество восстановлено' : 'Качество в норме';
    get('scenarioNote').textContent = alert ?
      'Прогнозы сопоставили с чужими результатами. Проверка заблокировала бы выпуск.' :
      restored ? 'Прогнозы снова совпадают с игроками по ID запроса.' :
      'Ошибка ниже порога. Модель прошла проверку.';
    get('monitorStep').textContent = alert ? 'Проверить восстановление' : restored ?
      'Вернуться к началу' : 'Смоделировать ухудшение';
  }

  function renderLive() {
    const t = report.traffic;
    const hasAlerts = t.alerts.length > 0;
    get('trafficWarning').hidden = !hasAlerts;
    get('liveState').textContent = hasAlerts ? 'Проверьте '+t.alerts.join(', ') : 'API доступен';
    get('liveState').classList.toggle('warning',hasAlerts);
    get('monitorRequests').textContent = t.requests;
    get('monitor4xx').textContent = t.client_errors;
    get('monitor5xx').textContent = t.server_errors;
    get('monitorLatency').textContent = t.p95_ms === null ? '—' : timing.format(t.p95_ms)+' мс';
    get('trafficTime').textContent = 'Обновлено в '+new Date().toLocaleTimeString('ru-RU');
    get('trafficCaption').textContent = 'До '+t.window+' последних запросов /predict в этом процессе. '+
      '95% успешных запросов занимают не больше указанного времени.';
    get('monitorVersion').textContent = 'v'+report.model_version;
    get('monitorApp').textContent = report.app_version;
    get('testCount').textContent = 'Brier на всём тесте · '+report.quality.test_n+' игроков';
    get('testBrier').textContent = fmt.format(report.quality.test_brier);
    get('monitorRegistry').textContent = report.registry+' / '+report.model_version+' · релиз '+report.release;
    get('monitorRun').textContent = report.run_id;
    get('monitorSource').textContent = report.training_ref.startsWith('refs/tags/') ?
      'Тег Git · '+report.training_ref.slice(10) : report.training_ref;
    get('monitorHash').textContent = report.sha256;
  }

  async function refresh() {
    if (!dialog.open || pending) return;
    clearTimeout(timer);
    const controller = pending = new AbortController();
    const timeout = setTimeout(() => controller.abort(),10000);
    get('monitorRefresh').disabled = get('monitorRetry').disabled = true;
    try {
      const response = await fetch('/monitoring', {signal:controller.signal,cache:'no-store'});
      if (!response.ok) throw new Error();
      const data = await response.json();
      if (!dialog.open || pending !== controller) return;
      if (report?.run_id !== data.run_id) phase = 'normal';
      report = data;
      renderLive();
      showQuality();
      get('monitorLoading').hidden = get('monitorRetry').hidden = true;
      get('monitorBody').hidden = false;
    } catch {
      if (!dialog.open || pending !== controller) return;
      get('monitorBody').hidden = true;
      get('monitorLoading').textContent = 'Не удалось получить показатели. Проверь доступность сервиса.';
      get('monitorLoading').hidden = get('monitorRetry').hidden = false;
    } finally {
      clearTimeout(timeout);
      if (pending === controller) {
        pending = null;
        get('monitorRefresh').disabled = get('monitorRetry').disabled = false;
        if (dialog.open) timer = setTimeout(refresh,15000);
      }
    }
  }

  get('monitorOpen').addEventListener('click', () => {
    phase = 'normal';
    selectTab(get('qualityTab'));
    get('monitorDetail').open = get('qualityDetails').open = false;
    get('monitorBody').hidden = get('monitorRetry').hidden = true;
    get('monitorLoading').textContent = 'Получаю данные…';
    get('monitorLoading').hidden = false;
    dialog.showModal();
    dialog.scrollTop = 0;
    refresh();
  });
  get('monitorStep').addEventListener('click', () => {
    phase = {normal:'degraded',degraded:'restored',restored:'normal'}[phase];
    showQuality();
  });
  get('monitorRefresh').addEventListener('click',refresh);
  get('monitorRetry').addEventListener('click',refresh);
  get('monitorClose').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
  dialog.addEventListener('close', () => {
    clearTimeout(timer);
    pending?.abort();
    pending = null;
  });
})();
