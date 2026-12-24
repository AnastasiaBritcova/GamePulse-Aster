'use strict';

// A beam travels from the sun through a grid of two-sided, 45° mirrors.
// A flipped bit represents one quarter-turn of the corresponding mirror.
const LightPuzzle = (() => {
  const boards = [
    ['Первая искра', 3, [
      '......',
      'S..A..',
      '......',
      '...B.T',
      '......'
    ]],
    ['Двойной поворот', 4, [
      '......',
      'S.A...',
      '......',
      '..A..T',
      '......'
    ]],
    ['Путеводная звезда', 5, [
      '......',
      '.B.*A.',
      '......',
      'SB..BT',
      '......'
    ]],
    ['Переплетение', 6, [
      '.BB*A.',
      '......',
      'S...B.',
      '..*.A.',
      '..A..T'
    ]],
    ['Сердце мастерской', 8, [
      '...A.T',
      'BB.AB.',
      '.*.A*B',
      'S...A.',
      '.A*.B.'
    ]],
    ['Лунная арка', 9, [
      '..BA..',
      'S*B*..',
      '...*BA',
      '...AB*',
      '.....T'
    ]],
    ['Звёздная река', 10, [
      '.B**.A',
      '.*...*',
      'SB..BB',
      '..B*B.',
      '.TB...'
    ]],
    ['Небесный мост', 11, [
      '......',
      '......',
      'B****A',
      'A.ABA*',
      'S*BTAB'
    ]],
    ['Тихая орбита', 12, [
      'S**A..',
      '.B*B..',
      '.*B.*T',
      'BBAA..',
      'A**B..'
    ]],
    ['Рассвет мастерской', 13, [
      'S**A..',
      'B*A*..',
      'AA**..',
      'BB*AA.',
      'T.A*B.'
    ]]
  ];
  const cols = 6, rows = 5;
  const levels = boards.map(([title, limit, lines]) => {
    const cells = lines.join('');
    const mirrors = [], stars = [];
    for (const [index, cell] of [...cells].entries()) {
      if ('AB'.includes(cell)) mirrors.push(index);
      if (cell === '*') stars.push(index);
    }
    return {title, limit, cells, mirrors, stars, sun:cells.indexOf('S'), target:cells.indexOf('T')};
  });

  const center = i => [(i%cols + .5)*100, (Math.floor(i/cols) + .5)*100];
  const backslash = (level, mask, index) =>
    (level.cells[level.mirrors[index]] === 'B') !== Boolean(mask & (1 << index));

  function trace(level, mask) {
    let [x, y] = center(level.sun);
    let dx = 1, dy = 0;
    const points = [[x,y]], stars = new Set(), order = [];
    // At most four directed visits per cell. Bound the walk even for malformed boards.
    for (let steps = 0; steps < cols * rows * 4; steps++) {
      x += 100*dx;
      y += 100*dy;
      if (x < 0 || x >= cols*100 || y < 0 || y >= rows*100) {
        points.push([x - 50*dx, y - 50*dy]);
        break;
      }
      const at = Math.floor(y/100)*cols + Math.floor(x/100);
      if (at === level.target) {
        points.push([x,y]);
        return {points, stars, order, hit:true, won:stars.size === level.stars.length};
      }
      if (level.cells[at] === '*') stars.add(at);
      const index = level.mirrors.indexOf(at);
      if (index < 0) continue;
      order.push(index);
      points.push([x,y]);
      [dx,dy] = backslash(level,mask,index) ? [dy,dx] : [-dy,-dx];
    }
    return {points, stars, order, hit:false, won:false};
  }

  function hint(level, mask) {
    // At most 2,048 orientations per board. Only mirrors on a winning path matter.
    let best = null;
    for (let candidate = 0; candidate < (1 << level.mirrors.length); candidate++) {
      const route = trace(level, candidate);
      if (!route.won) continue;
      const moves = [...new Set(route.order)].filter(i => (mask ^ candidate) & (1 << i));
      if (!best || moves.length < best.length) best = moves;
    }
    return best;
  }

  // Repeated hints in one attempt are a single feature event, as in the simulator.
  function hintCounter() {
    let count = 0, used = false;
    return {
      begin() { used = false; },
      record() { if (!used) count++; used = true; },
      get count() { return count; }
    };
  }

  // A demo profile assumes the player never reopened the game during day one.
  function dayProfile({elapsed, wins, losses, resets, playing, hints, invited, bought}) {
    const unfinished = resets + Number(playing);
    const duration = Math.min(86400, Math.max(1, Math.ceil(elapsed / 1000), hints,
      wins + losses + unfinished));
    return {sessions_24h:1, play_seconds_24h:duration, first_session_seconds:duration,
      inactive_seconds:86400-duration, levels_completed:wins, losses,
      unfinished_attempts:unfinished, hints_used:hints, invited_by_friend:Number(invited),
      bought_moves:Number(bought)};
  }

  return {levels, cols, rows, center, backslash, trace, hint, hintCounter, dayProfile};
})();

// The game stays in memory. Only an explicit action sends a demo profile to the form.
if (typeof document !== 'undefined') {
  const {levels, cols, center, backslash, trace, hint} = LightPuzzle;
  const byId = id => document.getElementById(id);
  const game = byId('lightGame');
  const stage = byId('gameBoard');
  const controls = byId('gameControls');
  const next = byId('gameNext');
  const tip = byId('gameTip');
  const gems = byId('lightGems');
  const mirrors = byId('lightMirrors');
  const prompts = [
    'Поверни верхнее зеркало, чтобы направить луч к нижнему и зажечь кристалл.',
    'Поверни оба зеркала. Луч должен добраться до кристалла за четыре хода или меньше.',
    'Теперь по пути к кристаллу нужно зажечь звезду. Она светится, пока через неё проходит луч.',
    'Зажги обе звезды одним лучом. Подумай, как провести его через поле сверху вниз.',
    'Соедини три звезды и кристалл одним лучом. Остерегайся короткого пути без звёзд!',
    'Четыре звезды рассыпались по арке. Начни с зеркала справа от первой звезды.',
    'Найди путь от левого берега к верхнему ряду, а затем спускайся к кристаллу.',
    'Дотянись до звёзд на мосту. Прежде чем идти к кристаллу, зажги все шесть.',
    'Семь звёзд образуют орбиту. Проследи за лучом от солнца до самого низа.',
    'Последнее испытание! Собери восемь звёзд и верни свет в мастерскую.'
  ];
  const praise = [
    'Кристалл зажёгся! Теперь попробуем провести луч через два зеркала.',
    'Отлично! Дальше нам пригодится свет звёзд.',
    'Первая звезда сияет! Посмотрим, сможешь ли ты зажечь сразу две.',
    'Две звезды сияют. В сердце мастерской нас ждёт третья.',
    'Полпути пройдено! Лунная арка открыта.',
    'Свет проходит сквозь арку. Впереди звёздная река.',
    'Мы перебрались на другой берег. Видишь мост?',
    'Мост засиял. Осталось два кристалла!',
    'Ещё один кристалл, и в мастерской наступит рассвет.'
  ];
  let number = 0, mask = 0, moves = 0, attempt = 1, total = 0, phase = 'play';
  let level = levels[0];
  const buy = byId('gameBuy');
  const invited = new URLSearchParams(location.search).get('invite') === 'aster';
  let coins = 30, bonus = 0, wins = 0, losses = 0;
  const price = 10, extraMoves = 3;
  let hints = LightPuzzle.hintCounter();
  let resets = 0, bought = false, elapsed = 0, started = null;
  const activeTime = () => elapsed + (started == null ? 0 : performance.now() - started);
  function trackActivity() {
    elapsed = activeTime();
    started = game.open && !document.hidden && phase !== 'done' ? performance.now() : null;
  }
  document.addEventListener('visibilitychange', trackActivity);
  game.addEventListener('close', trackActivity);
  byId('useGame').addEventListener('click', () => {
    const detail = LightPuzzle.dayProfile({elapsed:activeTime(), wins, losses, resets, hints:hints.count,
      playing:phase === 'play', invited, bought});
    game.close();
    document.dispatchEvent(new CustomEvent('gamepulse:profile', {detail}));
  });

  function svg(tag, parent, attrs) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key,value] of Object.entries(attrs)) node.setAttribute(key, value);
    parent.append(node);
    return node;
  }

  function piece(parent, symbol, cell) {
    const group = svg('g', parent, {transform:'translate('+center(cell)+')'});
    return svg('use', group, {href:'#'+symbol});
  }

  function makeBoard() {
    mirrors.replaceChildren();
    controls.replaceChildren();
    gems.replaceChildren();
    piece(gems, 'gameSun', level.sun);
    piece(gems, 'gameGem', level.target);
    for (const star of level.stars) piece(gems, 'gameStar', star);
    level.mirrors.forEach((cell,i) => {
      piece(mirrors, 'gameMirror', cell);
      const [x,y] = center(cell);
      const button = document.createElement('button');
      button.type = 'button';
      button.style.left = (x/6)+'%';
      button.style.top = (y/5)+'%';
      button.addEventListener('click', () => {
        if (phase !== 'play') return;
        mask ^= 1 << i;
        moves++;
        total++;
        render();
      });
      controls.append(button);
    });
  }

  const position = cell => 'ряд '+(Math.floor(cell/cols)+1)+', столбец '+(cell%cols+1);
  function render() {
    const route = trace(level, mask);
    const last = number === levels.length-1;
    const wasPlaying = phase === 'play';
    phase = route.won ? (last ? 'done' : 'won') : moves >= level.limit + bonus ? 'lost' : 'play';
    if (wasPlaying && route.won) {
      wins++;
      coins += 10;
    }
    if (wasPlaying && phase === 'lost') losses++;
    if (phase === 'done') trackActivity();
    byId('coins').textContent = coins;
    byId('gameSummary').textContent = 'Побед '+wins+' · Поражений '+losses;
    buy.hidden = phase !== 'lost';
    buy.disabled = coins < price;
    buy.textContent = coins < price ? 'Не хватает монет' : 'Купить 3 хода за 10 монет';
    const playing = phase === 'play';
    const message = route.hit && !route.won ?
      'Луч дошёл до кристалла, но зажглись не все звёзды. Попробуй изменить путь.' : prompts[number];
    game.dataset.phase = phase;
    byId('gameChapter').textContent = 'Уровень '+(number+1)+' из '+levels.length;
    byId('gameTitle').textContent = phase === 'done' ? 'Мастерская сияет!' : level.title;
    byId('gameProgress').replaceChildren();
    levels.forEach((_,i) => {
      const gem = document.createElement('i');
      if (i < number || (i === number && route.won)) gem.className = 'passed';
      else if (i === number) gem.className = 'current';
      byId('gameProgress').append(gem);
    });
    byId('turns').textContent = moves+' / '+(level.limit+bonus);
    byId('gameTries').querySelector('b').textContent = attempt;
    byId('gameStars').hidden = !level.stars.length;
    byId('gameStars').querySelector('b').textContent = route.stars.size+' / '+level.stars.length;
    byId('gameSpeaker').textContent = route.won ? (last ? 'Десять из десяти!' : 'Уровень пройден!') :
      playing ? 'Астер' : 'Ходы закончились';
    tip.textContent = phase === 'done' ?
      'Все кристаллы горят! Ты прошёл всю игру за '+total+' ходов. Награда за финал — 10 монет.' :
      route.won ? praise[number]+' +10 монет.' : playing ?
      (invited && !total ? 'Друг пригласил тебя в мастерскую! ' : '')+message :
      (coins >= price ? 'Купи ходы за игровые монеты и сохрани зеркала на месте или начни уровень заново бесплатно.' :
       'Попробуй снова бесплатно. За каждую победу ты получишь 10 монет.');
    byId('gameReset').hidden = !playing;
    byId('gameReset').disabled = !moves;
    byId('gameHint').hidden = !playing;
    next.hidden = playing;
    next.textContent = phase === 'done' ? 'Сыграть ещё раз' :
      phase === 'lost' ? 'Заново бесплатно' : 'Следующий уровень';
    const points = route.points.map(p => p.join(',')).join(' ');
    for (const ray of byId('lightRay').children) ray.setAttribute('points',points);
    gems.children[1].classList.toggle('lit', route.won);
    level.stars.forEach((cell,i) => gems.children[i+2].classList.toggle('lit', route.stars.has(cell)));
    level.mirrors.forEach((cell,i) => {
      const tilt = backslash(level,mask,i);
      const mirror = mirrors.children[i];
      mirror.firstElementChild.style.transform = 'rotate('+(tilt ? 45 : -45)+'deg)';
      mirror.classList.toggle('lit',route.order.includes(i));
      const button = controls.children[i];
      button.disabled = !playing;
      button.classList.remove('suggested');
      button.setAttribute('aria-label','Зеркало '+(i+1)+', '+position(cell)+
        (tilt ? ', наклон вправо вниз' : ', наклон вправо вверх')+
        (route.order.includes(i) ? ', на пути луча' : ''));
    });
    if (!playing) next.focus({preventScroll:true});
  }

  function begin(index, retry = false) {
    number = index;
    level = levels[index];
    hints.begin();
    moves = mask = bonus = 0;
    phase = 'play';
    attempt = retry ? attempt+1 : 1;
    makeBoard();
    render();
    byId('gameTitle').focus({preventScroll:true});
    game.scrollTop = 0;
  }

  byId('gameHint').addEventListener('click', () => {
    hints.record();
    const path = hint(level,mask);
    if (path.length > level.limit+bonus-moves) {
      tip.textContent = 'На этот путь уже не хватит ходов. Нажми на круглую стрелку и попробуй с начала уровня.';
      byId('gameReset').focus({preventScroll:true});
      return;
    }
    const i = path[0];
    const button = controls.children[i];
    button.classList.add('suggested');
    tip.textContent = 'Поверни подсвеченное зеркало ('+position(level.mirrors[i])+').';
    button.focus({preventScroll:true});
  });
  byId('gameReset').addEventListener('click', () => {
    resets++;
    begin(number,true);
  });
  buy.addEventListener('click', () => {
    if (phase !== 'lost' || coins < price) return;
    bought = true;
    coins -= price;
    bonus += extraMoves;
    hints.begin();
    attempt++;
    render();
    tip.textContent = 'Добавлено 3 хода. Зеркала на месте, можно продолжать!';
    controls.children[0].focus({preventScroll:true});
  });
  next.addEventListener('click', () => {
    if (phase === 'done') {
      elapsed = total = wins = losses = resets = 0;
      hints = LightPuzzle.hintCounter();
      bought = false;
      coins = 30;
      begin(0);
      trackActivity();
    } else if (phase === 'lost') begin(number,true);
    else if (phase === 'won') begin(number+1);
  });
  byId('gameOpen').addEventListener('click', () => {
    if (!controls.childElementCount) {
      const sparks = byId('lightSparks');
      for (let i=0; i<82; i++) {
        svg('circle',sparks,{cx:(17+i*137)%600, cy:(31+i*i*73)%500,
          r:i%8 === 0 ? 1.7 : .9, fill:i%3 ? '#90cbff' : '#ffe09e', opacity:.22+(i%5)*.1});
      }
      begin(0);
    }
    game.showModal();
    trackActivity();
    game.scrollTop = 0;
  });
  byId('gameClose').addEventListener('click', () => game.close());
  game.addEventListener('click', e => { if (e.target === game) game.close(); });
}
