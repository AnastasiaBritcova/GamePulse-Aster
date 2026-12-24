'use strict';
(() => {
  const log = el('conversationLog'), box = el('question'), composer = el('askAster');
  const tabs = [...el('asterTabs').querySelectorAll('button')];
  const labels = {predict_d1:'Прогноз модели D1', compare_profiles:'Два расчёта D1', retention:'Удержание по версиям',
    release_notes:'Что изменили в игре', retention_trend:'Сравнение удержания', window:'Определение удержания',
    game_metric:'Показатель из сводки', return_segments:'Возврат по группам игроков',
    memory:'Предыдущая реплика и её данные', brainstorm:'Обсуждение игровой идеи',
    scan_levels:'Проверка 10 уровней', inspect_level:'Статистика уровня', draft:'Подготовка задачи',
    handbook:'Оглавление справочника', retrieve:'Поиск в справочнике', cite:'Сверка источника', guard:'Проверка прав', scope:'Проверка доступных данных'};
  const actions = {predict:'прогноз', simulate:'сценарии', release:'релиз', level:'уровень',
    search:'справочник', ticket:'задача', unknown:'нет инструмента', investigate:'исследовать',
    notes:'состав обновления', trend:'динамика удержания', metric:'метрика', scan:'сравнение уровней',
    definition:'определение', clarify:'уточнить', unsupported:'нет данных', progress:'цель и прогресс',
    daily:'ежедневная головоломка', hint:'подсказка',
    summary:'итог', X:'отрывок 1', Y:'отрывок 2'};
  let session = null, busy = false, revision = 0, proposal = null;
  const node = (type, text, cls = '') => {
    const n = document.createElement(type);
    n.className = cls;
    n.textContent = text;
    return n;
  };
  const bottom = () => { log.scrollTop = log.scrollHeight; };
  function say(text, cls = '') {
    const message = node('div', text, 'utterance '+cls);
    log.append(message);
    bottom();
    return message;
  }
  async function request(route, payload) {
    const response = await fetch('/aster/'+route, payload ? {
      method:'POST', headers:{'Content-Type':'application/json','X-Aster':'1'},
      body:JSON.stringify(payload), signal:AbortSignal.timeout(90000)
    } : {signal:AbortSignal.timeout(8000)});
    const data = await response.json();
    if (!response.ok) throw Error(data.detail || 'Запрос не прошёл. Попробуй ещё раз.');
    return data;
  }
  function pending(value) {
    busy = value;
    composer.querySelector('button').disabled = value;
    el('clearChat').disabled = value;
    log.querySelectorAll('button').forEach(b => b.disabled = value);
  }
  function reset() {
    revision++;
    session = proposal = null;
    log.replaceChildren();
    box.value = '';
    el('starterQuestions').hidden = false;
    pending(false);
    if (currentForecast) {
      say('По текущему профилю шанс возврата на D1 — '+probabilityText(currentForecast.data.p_d1)+
          '. Могу пересчитать прогноз для другого сценария или найти, где игроки застревают после обновления.');
    }
  }
  function issue(data, title) {
    const card = node('article','','issue');
    card.append(node('h3',title), node('div',data.body || data.text));
    return card;
  }
  async function refresh() {
    const list = el('boardList');
    list.replaceChildren(node('div','Обновляю список…'));
    try {
      const data = await request('board');
      list.replaceChildren();
      if (!data.issues.length) {
        const empty = node('div','','empty');
        empty.append(node('h3','Задач пока нет'), node('div','Попроси Астера проверить уровень и создать задачу. Она появится здесь после подтверждения.'));
        list.append(empty);
      }
      for (const item of data.issues) {
        const card = issue(item,'№'+item.id+' · '+item.title);
        card.append(node('small',item.created+' UTC'));
        list.append(card);
      }
    } catch { list.replaceChildren(node('div','Не удалось загрузить список. Открой вкладку ещё раз.')); }
  }
  function view(name) {
    for (const tab of tabs) {
      const active = tab.dataset.view === name;
      tab.setAttribute('aria-pressed', String(active));
      el(tab.dataset.view).hidden = !active;
    }
    if (name === 'boardView') refresh();
    if (name === 'conversation') bottom();
  }
  function retire(status) {
    if (!proposal) return;
    proposal.replaceWith(node('small',status));
    proposal = null;
  }
  function approval(message, draft) {
    const card = issue(draft,draft.title);
    proposal = node('div','','issue-controls');
    for (const approved of [true,false]) {
      const b = node('button', approved ? 'Сохранить задачу' : 'Отменить');
      b.type = 'button';
      proposal.append(b);
      b.addEventListener('click', async () => {
        if (busy) return;
        const rev = revision;
        pending(true);
        try {
          const res = await request('decision',{session,nonce:draft.nonce,approved});
          if (rev === revision) {
            retire(res.answer);
            bottom();
          }
        } catch (ex) {
          if (rev === revision) say('Проверь вкладку «Задачи». '+ex.message,'problem');
        } finally { if (rev === revision) pending(false); }
      });
    }
    card.append(proposal);
    message.append(card);
  }
  function showHandbook(message, sections) {
    const list = node('div','','handbook');
    for (const entry of sections) {
      const row = node('details','');
      row.append(node('summary',entry.section+'. '+entry.title),node('div',entry.text));
      row.addEventListener('toggle', () => {
        if (!row.open) return;
        for (const other of list.children) if (other !== row) other.open = false;
        row.scrollIntoView({block:'nearest'});
      });
      list.append(row);
    }
    message.append(list);
  }
  function explain(message, data) {
    const trace = data.trace;
    const details = node('details','');
    details.append(node('summary','Как получен ответ · '+(trace.prompt+trace.completion)+' ток. · '+Math.round(trace.ms)+' мс'));
    if (trace.prompt || trace.completion) {
      details.append(node('div','Токены Qwen · вход '+trace.prompt+' · выход '+trace.completion));
    }
    for (const [i,step] of trace.steps.entries()) {
      if (step.tool === 'compose') {
        const status = {generated:'сформулировала ответ',filtered:'показаны только данные после проверки',
          unavailable:'генерация недоступна'};
        details.append(node('div',(i+1)+'. '+step.model+' · '+status[step.outcome]+
          ' · вход '+step.prompt+' · выход '+step.completion));
        continue;
      }
      const title = step.tool === 'llm' ? 'Qwen3-0.6B → '+(actions[step.choice] || 'остановка')+
        (step.adjusted ? ' · Python уточнил → '+actions[step.adjusted] : '') :
        (labels[step.tool] || step.tool)+(step.section ? ' · §'+step.section : '')+
        (step.count ? ' · '+step.count : '')+(step.level ? ' '+step.level : '')+
        (step.day ? ' · D'+step.day : '')+(step.version ? ' · '+step.version : '')+
        (step.days ? ' · '+step.days.map(d => 'D'+d).join(', ') : '');
      details.append(node('div',(i+1)+'. '+title));
    }
    message.append(details);
    details.addEventListener('toggle', () => { if (details.open) details.scrollIntoView({block:'nearest'}); });
  }
  async function send(text) {
    if (busy || !text || !currentForecast) return;
    const rev = revision;
    retire('Предложение устарело после нового вопроса.');
    log.querySelectorAll('.propose-issue').forEach(n => n.remove());
    el('starterQuestions').hidden = true;
    box.value = '';
    say(text, 'visitor');
    const waiting = say('Проверяю…', 'wait');
    const thinking = setTimeout(() => { waiting.textContent = 'Формулирую ответ на этом компьютере…'; }, 1800);
    pending(true);
    try {
      const data = await request('chat',{question:text,session,profile:currentForecast.values});
      if (rev !== revision) return;
      session = data.session;
      waiting.remove();
      const profileResult = data.generated && ['predict','simulate'].includes(data.status);
      const sections = data.facts?.sections;
      const message = say(profileResult ? data.evidence : data.answer);
      if (sections?.length) {
        message.textContent = data.answer.split('\n')[0];
        showHandbook(message,sections);
      }
      if (profileResult) {
        const comment = node('details','','evidence');
        comment.append(node('summary','Как Астер это объясняет'),node('div',data.answer));
        message.append(comment);
        comment.addEventListener('toggle', () => { if (comment.open) comment.scrollIntoView({block:'nearest'}); });
      } else if (data.generated && data.evidence && data.status !== 'idea') {
        const facts = node('details','','evidence');
        const title = ['notes','search','definition'].includes(data.status) ? 'Сверить с источником' : 'Данные для ответа';
        facts.append(node('summary',title),node('div',data.evidence));
        message.append(facts);
        facts.addEventListener('toggle', () => { if (facts.open) facts.scrollIntoView({block:'nearest'}); });
      } else if (data.generated === false) {
        message.append(node('small','Свободный ответ недоступен · показаны исходные данные'));
      }
      if (data.source && !sections) message.append(node('small',data.source));
      if (data.draft) approval(message,data.draft);
      const level = data.facts?.worst?.level || data.facts?.level;
      if (level) {
        const button = node('button','Подготовить задачу · уровень '+level,'propose-issue');
        button.type = 'button';
        button.addEventListener('click', () => send('Создай задачу на проверку уровня '+level));
        message.append(button);
      }
      explain(message,data);
      if (sections?.length) message.scrollIntoView({block:'start'});
      else bottom();
    } catch (ex) {
      if (rev !== revision) return;
      waiting.remove();
      say(ex.message || 'Не удалось получить ответ. Попробуй ещё раз.', 'problem');
    } finally { clearTimeout(thinking); if (rev === revision) pending(false); }
  }
  // В самостоятельной сборке сервиса D1 без агента остаётся исходное сравнение.
  fetch('/aster/board').then(r => {
    if (!r.ok) return;
    aster.classList.add('connected');
    el('asterOpen').querySelector('span').lastChild.textContent = 'Открыть чат с аналитиком';
    el('asterTitle').textContent = 'Астер';
    aster.querySelector('.aster-intro p').textContent = 'Игровой аналитик';
    el('asterTabs').hidden = false;
    document.addEventListener('gamepulse:reset',reset);
    tabs.forEach(tab => tab.addEventListener('click', () => view(tab.dataset.view)));
    el('asterOpen').addEventListener('click', () => {
      if (!log.childElementCount) reset();
      view('conversation');
      if (!matchMedia('(pointer:coarse)').matches) box.focus({preventScroll:true});
    });
    el('clearChat').addEventListener('click', () => { reset(); box.focus(); });
    composer.addEventListener('submit', e => { e.preventDefault(); send(box.value.trim()); });
    el('starterQuestions').querySelectorAll('button').forEach(b => b.addEventListener('click', () => send(b.textContent)));
  }).catch(() => {});
})();
