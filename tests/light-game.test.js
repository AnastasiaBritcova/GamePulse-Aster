// Run after gamepulse/static/light-game.js in a JS shell (no DOM required).
(() => {
  const {levels, cols, rows, trace, hint} = LightPuzzle;
  function assert(ok, message) {
    if (!ok) throw new Error(message);
  }
  const hints = LightPuzzle.hintCounter();
  for (let i=0; i<40; i++) hints.record();
  assert(hints.count === 1, 'Count only one hint event per attempt');
  hints.begin();
  hints.begin();
  hints.record();
  assert(hints.count === 2, 'Count a new attempt once');
  const intro = levels[0];
  assert(trace(intro,1).won && !trace(intro,2).won, 'Tutorial must allow a wrong choice');
  let mask = 0;
  for (let i=0; i<intro.limit; i++) {
    mask ^= 2;
    assert(!trace(intro,mask).won, 'The tutorial can run out of moves');
  }
  const game = {elapsed:12345, wins:2, losses:1, resets:1, playing:true, hints:3,
    invited:true, bought:true};
  const profile = LightPuzzle.dayProfile(game);
  assert(profile.play_seconds_24h === 13 && profile.first_session_seconds === 13 &&
    profile.inactive_seconds === 86387 && profile.sessions_24h === 1, 'Single session clock');
  assert(profile.levels_completed === 2 && profile.unfinished_attempts === 2 &&
    profile.losses === 1 && profile.hints_used === 3 && profile.bought_moves === 1 &&
    profile.invited_by_friend === 1, 'Wrong player profile');
  assert(LightPuzzle.dayProfile({...game,playing:false}).unfinished_attempts === 1,
    'Completed attempts should not count as unfinished');
  assert(levels.length === 10, 'Expected 10 levels');
  for (const [n,level] of levels.entries()) {
    const {cells, limit, mirrors, stars} = level;
    assert(cells.length === cols * rows && /^[.AB*TS]+$/.test(cells), level.title);
    assert(cells.match(/S/g)?.length === 1 && cells.match(/T/g)?.length === 1, level.title);
    assert(stars.length === Math.max(0,n-1), level.title);
    let shortest = Infinity, hitWithoutStars = false;
    for (let mask = 0; mask < 1 << mirrors.length; mask++) {
      const result = trace(level,mask);
      assert(result.won === (result.hit && result.stars.size === stars.length), 'Wrong win condition');
      if (result.hit && !result.won) hitWithoutStars = true;
      if (result.won) shortest = Math.min(shortest, mask.toString(2).replace(/0/g,'').length);
    }
    assert(shortest === [1,2,3,4,7,7,8,9,10,11][n] && shortest <= limit, 'Level difficulty or solvability changed');
    if (n === 4) assert(hitWithoutStars, 'Expected a decoy path on level five');
    // Follow repeated hints, including after any one wrong initial move.
    for (const start of [0, ...mirrors.map((_,i) => 1 << i)]) {
      let mask = start;
      for (let count = 0; count <= mirrors.length; count++) {
        const path = hint(level,mask);
        if (trace(level,mask).won) {
          assert(!path.length, 'Won boards need no hints');
          break;
        }
        assert(path.length && trace(level,mask).order.includes(path[0]), 'Hint must start on live beam');
        mask ^= 1 << path[0];
      }
      assert(trace(level,mask).won, 'Hints failed to reach a solution');
    }
  }
})();
