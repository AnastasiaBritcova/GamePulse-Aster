'use strict';

const el = id => document.getElementById(id);
const form = el('form');
const submit = form.querySelector('[type=submit]');
const percent = new Intl.NumberFormat('ru-RU', {style:'percent', maximumFractionDigits:1});
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
let pending, frame, requestId = '', previousProbability = 0;
let currentForecast, comparison;
const aster = el('aster');
const compare = el('asterCompare');

// The dial ranges from 0 to 100% in steps of two percentage points.
for (let i = 0; i <= 50; i++) {
  const tick = document.createElementNS('http://www.w3.org/2000/svg','path');
  const major = i % 5 === 0;
  tick.setAttribute('d', 'M 44 171 h -' + (major ? 16 : 6));
  tick.setAttribute('stroke', major ? '#d7b376' : '#7f90ad');
  tick.setAttribute('stroke-width', major ? '1.5' : '1');
  tick.setAttribute('transform', 'rotate(' + (i * 3.6) + ' 180 171)');
  el('ticks').append(tick);
}
if (!reducedMotion.matches) {
  for (let i = 0; i < 26; i++) {
    const dot = document.createElement('i');
    const size = i % 4 === 0 ? 3 : 1.5;
    Object.assign(dot.style, {left: (i * 37 % 99) + '%', top: (16 + i * 23 % 66) + '%',
      width: size+'px', height: size+'px', animationDelay: -(i * 2.73 % 15)+'s'});
    el('motes').append(dot);
  }
}

function probabilityText(p) {
  return p > 0 && p < .0005 ? '< 0,1 %' : p < 1 && p >= .9995 ? '> 99,9 %' : percent.format(p);
}

function setDial(p) {
  cancelAnimationFrame(frame);
  const output = el('probability');
  const empty = p == null;
  output.textContent = empty ? '—' : probabilityText(p);
  output.classList.toggle('compact', output.textContent.length > 6);
  el('pointer').setAttribute('visibility', empty ? 'hidden' : 'visible');
  el('arc').style.visibility = empty || p === 0 ? 'hidden' : 'visible';
  if (empty) return;
  const from = previousProbability;
  const start = performance.now();
  function move(now) {
    const t = reducedMotion.matches ? 1 : Math.min(1, Math.max(0, (now - start)/660));
    previousProbability = from + (p-from) * (1-Math.pow(1-t, 3));
    const angle = Math.PI * previousProbability;
    const x = 180-129*Math.cos(angle);
    const y = 171-129*Math.sin(angle);
    el('pointer').setAttribute('transform', 'translate('+x+' '+y+')');
    el('arc').setAttribute('stroke-dashoffset', 1-previousProbability);
    if (t<1) frame = requestAnimationFrame(move);
  }
  move(start);
}

function clearResult(text) {
  pending?.abort();
  pending = null;
  if (aster.open) aster.close();
  currentForecast = null;
  document.dispatchEvent(new Event('gamepulse:reset'));
  el('asterOpen').disabled = true;
  requestId = '';
  submit.disabled = false;
  el('forecast').removeAttribute('data-error');
  el('validation').hidden = true;
  el('status').textContent = '';
  el('request').textContent = '';
  el('copyId').hidden = true;
  el('trace').textContent = 'POST /predict';
  setDial(null);
  el('message').textContent = text;
}

function updateControls() {
  const seconds = el('duration').valueAsNumber;
  const single = el('sessions').valueAsNumber === 1;
  const first = el('firstDuration'), idle = el('idle');
  for (const field of [first,idle]) {
    if (single && !field.readOnly) field.dataset.previous = field.value;
    if (!single && field.readOnly) field.value = field.dataset.previous;
    field.readOnly = single;
    field.parentElement.classList.toggle('derived', single);
  }
  if (single) {
    first.value = el('duration').value;
    idle.value = seconds <= 86400 && seconds > 0 ? 86400 - seconds : '';
  }
  for (const [id,value,unit] of [['minutes',seconds,60],['firstMinutes',first.valueAsNumber,60],
      ['idleHours',idle.valueAsNumber,3600]]) {
    el(id).textContent = value >= unit && value <= 86400 ?
      (value%unit ? '≈' : '')+Math.round(value/unit)+(unit === 60 ? ' мин' : ' ч') : '';
  }
  el('winCount').textContent = 'из 10';
  const purchase = form.elements.bought_moves;
  purchase[0].disabled = !(el('losses').valueAsNumber > 0);
  if (purchase[0].disabled) purchase.value = '0';
  form.querySelectorAll('[data-step]').forEach(button => {
    const field = button.parentElement.querySelector('input');
    const val = field.valueAsNumber;
    button.disabled = field.readOnly || (+button.dataset.step < 0 ? val <= +field.min : val >= +field.max);
  });
}

document.addEventListener('gamepulse:profile', ({detail}) => {
  for (const [name,value] of Object.entries(detail)) form.elements.namedItem(name).value = String(value);
  updateControls();
  form.requestSubmit();
});

form.addEventListener('input', () => {
  updateControls();
  clearResult('Параметры изменились. Рассчитайте прогноз ещё раз.');
});
form.querySelectorAll('[data-step]').forEach(button => {
  button.addEventListener('click', () => {
    const field = button.parentElement.querySelector('input');
    const val = Number.isFinite(field.valueAsNumber) ? Math.round(field.valueAsNumber) : 0;
    field.value = Math.min(+field.max, Math.max(+field.min, val + Number(button.dataset.step)));
    field.dispatchEvent(new Event('input',{bubbles:true}));
  });
});

// Explain the same combinations that validate_input checks on the server.
function invalidCombination(v) {
  if (v.play_seconds_24h < v.first_session_seconds + v.sessions_24h - 1)
    return 'В общее время должна войти первая сессия и хотя бы секунда на каждую следующую.';
  if (v.play_seconds_24h + v.inactive_seconds + v.sessions_24h - 1 > 86400)
    return 'Игра и перерывы должны укладываться в 24 часа. Проверьте общее время в игре и время с последней активности.';
  const attempts = v.levels_completed + v.losses + v.unfinished_attempts;
  if (v.bought_moves && attempts < 2)
    return 'После покупки ходов укажите результат продолжения или прерванную попытку.';
  if (v.hints_used > attempts)
    return 'Попыток с подсказкой не может быть больше общего числа попыток ('+attempts+').';
  if (attempts > v.play_seconds_24h)
    return 'За это время столько попыток или подсказок невозможно. Проверьте значения.';
}

async function predict(values, signal) {
  const response = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify(values), signal});
  const data = await response.json();
  if (response.ok && (!Number.isFinite(data.p_d1) || data.p_d1 < 0 || data.p_d1 > 1))
    throw new Error('Некорректная вероятность');
  return {response, data};
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  clearResult('Рассчитываем прогноз…');
  const values = {};
  for (const [key,value] of new FormData(form))
    values[key] = Number(value);
  const problem = invalidCombination(values);
  if (problem) {
    el('validation').textContent = problem;
    el('validation').hidden = false;
    el('message').textContent = 'Проверьте параметры игрока.';
    return;
  }
  submit.disabled = true;
  const controller = pending = new AbortController();
  const timeout = setTimeout(() => controller.abort('timeout'),10000);
  try {
    const {response, data} = await predict(values, controller.signal);
    if (controller !== pending || controller.signal.aborted) return;
    el('trace').textContent = 'POST /predict' + (data.model_version ? ' · Модель v'+data.model_version : '');
    el('status').textContent = 'HTTP '+response.status;
    requestId = data.request_id || '';
    if (requestId) {
      el('request').textContent = 'request_id  '+requestId;
      el('copyId').hidden = false;
      el('copyId').querySelector('span').textContent = 'Скопировать ID запроса';
    }
    if (!response.ok) {
      el('forecast').setAttribute('data-error','');
      el('message').textContent = data.error || 'Не удалось рассчитать прогноз. Проверьте данные.';
      return;
    }
    const p = data.p_d1;
    currentForecast = {values, data};
    el('asterOpen').disabled = false;
    setDial(p);
    const count = document.createElement('strong');
    count.textContent = Math.round(100*p)+' из 100';
    el('message').replaceChildren('По прогнозу вернутся примерно ', count, ' похожих игроков.');
    if ((event.submitter || el('forecast').getBoundingClientRect().bottom < 90) &&
        window.matchMedia('(max-width: 855px)').matches)
      el('forecast').scrollIntoView({block:'nearest', behavior:reducedMotion.matches?'instant':'smooth'});
  } catch {
    if (pending !== controller || (controller.signal.aborted && controller.signal.reason !== 'timeout')) return;
    el('forecast').setAttribute('data-error','');
    el('message').textContent = 'Не удалось получить прогноз. Проверьте доступность сервиса и повторите запрос.';
  } finally {
    clearTimeout(timeout);
    if (pending === controller) {
      submit.disabled = false;
      pending = null;
    }
  }
});

function showGuide(results) {
  el('asterGuide').hidden = results;
  el('asterResults').hidden = !results;
  el('asterError').hidden = true;
  compare.disabled = false;
  compare.querySelector('span').textContent = results ? 'Вернуться к прогнозу' : 'Сравнить два исхода';
  if (aster.open) el('asterClose').focus({preventScroll:true});
  aster.scrollTop = 0;
}

el('asterOpen').addEventListener('click', () => {
  if (!currentForecast) return;
  el('asterChance').textContent = probabilityText(currentForecast.data.p_d1);
  showGuide(false);
  aster.showModal();
});
el('asterClose').addEventListener('click', () => aster.close());
aster.addEventListener('click', event => {
  if (event.target === aster) aster.close();
});
aster.addEventListener('close', () => {
  comparison?.abort();
  comparison = null;
});

compare.addEventListener('click', async () => {
  if (!el('asterResults').hidden) {
    showGuide(false);
    return;
  }
  const {values, data} = currentForecast;
  // Compare two attempts on the next level (the final level for a completed game).
  const base = Math.min(9, values.levels_completed);
  const minimum = base + Math.max(1, values.losses) + 1 + values.unfinished_attempts;
  const short = values.play_seconds_24h < minimum;
  const profile = short ? {...values, sessions_24h:1, play_seconds_24h:300,
    first_session_seconds:300, inactive_seconds:86100, losses:1, levels_completed:0,
    hints_used:0, unfinished_attempts:0} : values;
  const previous = short ? 0 : base;
  const controller = comparison = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 10000);
  el('asterError').hidden = true;
  compare.disabled = true;
  compare.querySelector('span').textContent = 'Считаю прогнозы…';
  try {
    // Keep the main forecast and its request ID intact. Reuse it for an identical profile.
    const [loss, win] = await Promise.all([0, 1].map(async completed => {
      const outcome = {...profile, levels_completed:previous+completed,
        losses:Math.max(1,profile.losses)+1-completed};
      if (Object.entries(outcome).every(([key,value]) => values[key] === value)) return data.p_d1;
      const result = await predict(outcome, controller.signal);
      if (!result.response.ok || result.data.model_version !== data.model_version) throw new Error();
      return result.data.p_d1;
    }));
    if (comparison !== controller || !aster.open) return;
    el('asterProfile').textContent = (short ? 'Короткий профиль. Пример на 5 минут · ' : '')+
      'Уровень '+(previous+1)+' · Сессий '+profile.sessions_24h+' · В игре '+profile.play_seconds_24h+' с';
    for (const [name,p] of [['loss',loss], ['win',win]]) {
      el(name+'Chance').textContent = probabilityText(p);
      el(name+'Bar').style.width = p*100+'%';
    }
    const difference = 100*(win-loss);
    const points = new Intl.NumberFormat('ru-RU', {maximumFractionDigits:1, signDisplay:'exceptZero'});
    el('asterDelta').textContent = (difference !== 0 && Math.abs(difference) < .05 ?
      'менее 0,1' : points.format(difference))+' п. п.';
    showGuide(true);
  } catch {
    if (comparison !== controller || !aster.open) return;
    controller.abort();
    showGuide(false);
    el('asterError').hidden = false;
  } finally {
    clearTimeout(timeout);
    if (comparison === controller) comparison = null;
  }
});

el('copyId').addEventListener('click', async () => {
  const id = requestId;
  const label = el('copyId').querySelector('span');
  try {
    await navigator.clipboard.writeText(id);
    if (requestId === id) label.textContent = 'ID скопирован';
  } catch {
    if (requestId === id) label.textContent = 'Выделите и скопируйте ID выше';
  }
});

fetch('/version').then(response => {
  if (!response.ok) throw new Error();
  return response.json();
}).then(data => {
  const release = document.createElement('span');
  release.className = 'release';
  release.textContent = 'Релиз '+data.app_version+' ·';
  el('version').replaceChildren(release, 'Модель v'+data.model_version);
  el('version').classList.add('ready');
  el('run').textContent = 'MLflow run_id  '+data.run_id;
}).catch(() => { el('version').textContent = 'Версия недоступна'; });
updateControls();
form.requestSubmit();
