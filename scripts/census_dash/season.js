window.mcFmt = {
  pct: d3.format('.1%'), pct0: d3.format('.0%'), int: d3.format(','), num1: d3.format(',.1f')
};
window.mcDate = d3.utcParse('%Y-%m-%d');
window.mcDay = d3.utcFormat('%b %-d');
window.mcFocus = null;
window.mcState = (...ids) => {
  const st = ids.map((id) => dash.data(id).status);
  if (st.every((s) => s === 'ok')) return 'ok';
  if (st.includes('error') || st.includes('missing')) return 'error';
  if (st.includes('loading')) return 'loading';
  return 'wait';
};
window.mcSettle = (el, state) => { if (state !== 'loading') el.classList.remove('dash-skeleton'); };
window.mcFail = (el, msg) => {
  const p = document.createElement('p'); p.className = 'err'; p.textContent = msg; el.replaceChildren(p);
};
// Series order and colour come from the archetype table: tracked decks by season share, then Other.
window.mcSeries = () => {
  const names = dash.data('archetypes').data.filter((r) => r.tracked).map((r) => r.archetype);
  names.push('Other');
  return names;
};
window.mcColor = (name) => {
  if (name === 'Other') return 'var(--cds-chart-muted)';
  const i = mcSeries().indexOf(name);
  return dash.colors[i % dash.colors.length];
};
window.mcDash = (name) => {
  const i = mcSeries().indexOf(name);
  return i >= dash.colors.length ? '5 3' : null;
};
window.mcOpacity = (name) => (mcFocus && mcFocus !== name ? 0.15 : 1);
window.mcSetFocus = (name) => {
  mcFocus = mcFocus === name ? null : name;
  ['season-area', 'top-lines', 'wr-lines', 'legend'].forEach((n) => dash.draw(n));
};
window.mcTip = (el) => {
  const tip = document.createElement('div'); tip.className = 'tip'; tip.hidden = true; el.appendChild(tip);
  tip.place = (px, py, W) => {
    const left = px + 14 + tip.offsetWidth > W ? px - tip.offsetWidth - 14 : px + 14;
    tip.style.left = Math.max(0, left) + 'px'; tip.style.top = py + 'px';
  };
  return tip;
};
window.mcTipRows = (tip, title, items) => {
  const head = document.createElement('div'); const b = document.createElement('b');
  b.textContent = title; head.appendChild(b);
  tip.replaceChildren(head, ...items.map(([name, text]) => {
    const r = document.createElement('div'); const sw = document.createElement('span');
    sw.className = 'sw'; sw.style.background = mcColor(name);
    r.append(sw, `${name}  ${text}`); return r;
  }));
  tip.hidden = false;
};

dash.draw('cell', (el) => {
  const src = el.dataset.source;
  const st = mcState(src);
  mcSettle(el, st);
  if (st !== 'ok') { el.textContent = '—'; return; }
  const rows = dash.data(src).data;
  let row;
  if (el.dataset.row != null) row = rows[+el.dataset.row];
  else {
    const conds = (el.dataset.where || '').split('&').filter(Boolean)
      .map((p) => p.split('=').map(decodeURIComponent));
    row = rows.find((r) => conds.every(([k, v]) => String(r[k]) === v));
  }
  const v = row ? row[el.dataset.field] : null;
  if (v == null) { el.textContent = '—'; return; }
  const f = mcFmt[el.dataset.fmt];
  el.textContent = f ? f(+v) : el.dataset.fmt === 'date' ? mcDay(mcDate(v)) : String(v);
});

dash.draw('legend', (el) => {
  if (mcState('archetypes') !== 'ok') { el.replaceChildren(); return; }
  el.replaceChildren(...mcSeries().map((n) => {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'lg';
    b.setAttribute('aria-pressed', String(mcFocus === n));
    b.style.opacity = mcOpacity(n);
    const sw = document.createElement('span'); sw.className = 'sw'; sw.style.background = mcColor(n);
    b.append(sw, n);
    b.onclick = () => mcSetFocus(n);
    return b;
  }));
});

dash.draw('season-area', (el) => {
  const st = mcState('share_by_day', 'archetypes');
  if (st === 'error') return mcFail(el, 'The daily shares did not load.');
  if (st !== 'ok') { el.textContent = '—'; return; }
  const names = mcSeries();
  const rows = dash.data('share_by_day').data;
  const byDate = d3.group(rows, (r) => r.date);
  const dates = [...byDate.keys()].sort();
  const wide = dates.map((d) => {
    const o = { date: mcDate(d), key: d };
    for (const r of byDate.get(d)) o[r.archetype] = +r.share;
    for (const n of names) o[n] = o[n] ?? 0;
    return o;
  });
  const stack = d3.stack().keys(names)(wide);
  const W = el.clientWidth || 640, H = 340, m = { t: 8, r: 12, b: 28, l: 40 };
  el.replaceChildren();
  const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
    .attr('aria-label', 'Stacked area chart of every archetype’s share of decks played each day of the season');
  const x = d3.scaleUtc().domain(d3.extent(wide, (d) => d.date)).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain([0, 1]).range([H - m.b, m.t]);
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`)
    .call(d3.axisBottom(x).ticks(Math.max(3, Math.floor(W / 110))).tickFormat(mcDay));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%')));
  const area = d3.area().x((d) => x(d.data.date)).y0((d) => y(d[0])).y1((d) => y(d[1])).curve(d3.curveLinear);
  svg.append('g').selectAll('path').data(stack).join('path')
    .attr('d', area).style('fill', (s) => mcColor(s.key)).style('fill-opacity', (s) => 0.85 * mcOpacity(s.key))
    .style('stroke', 'var(--color-bg)').attr('stroke-width', 0.5)
    .style('cursor', 'pointer').on('click', (ev, s) => mcSetFocus(s.key));
  // Name each band where it is thickest, if it is thick enough to hold a label.
  const lab = svg.append('g');
  for (const s of stack) {
    let best = null;
    s.forEach((d, i) => { const h = y(d[0]) - y(d[1]); if (!best || h > best.h) best = { h, i, d }; });
    if (!best || best.h < 16) continue;
    const i = Math.min(Math.max(best.i, 3), s.length - 4);
    const d = s[i];
    const t = lab.append('text').attr('class', 'on-area').attr('y', (y(d[0]) + y(d[1])) / 2 + 4)
      .attr('text-anchor', 'middle').text(s.key).style('opacity', mcOpacity(s.key));
    const w = t.node().getComputedTextLength();
    if (w > W * 0.4) { t.remove(); continue; }
    // Keep the label inside the plot, whichever day its band is thickest on.
    t.attr('x', Math.min(Math.max(x(d.data.date), m.l + w / 2 + 4), W - m.r - w / 2 - 4));
  }
  const guide = svg.append('line').attr('y1', m.t).attr('y2', H - m.b)
    .style('stroke', 'var(--cds-chart-reference)').attr('visibility', 'hidden');
  const tip = mcTip(el);
  const show = (ev) => {
    const [px, py] = d3.pointer(ev, svg.node());
    const t = x.invert(px);
    const i = d3.leastIndex(wide, (d) => Math.abs(d.date - t));
    const d = wide[i];
    guide.attr('x1', x(d.date)).attr('x2', x(d.date)).attr('visibility', 'visible');
    const items = names.filter((n) => d[n] > 0).sort((a, b) => d[b] - d[a]).map((n) => [n, mcFmt.pct(d[n])]);
    mcTipRows(tip, mcDay(d.date), items);
    tip.place(x(d.date), Math.min(py, H - tip.offsetHeight), W);
  };
  svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r).attr('height', H - m.t - m.b)
    .attr('fill', 'transparent').style('pointer-events', 'none');
  svg.on('pointermove', show).on('pointerleave', () => { tip.hidden = true; guide.attr('visibility', 'hidden'); });
});

// Weekly lines: one field of the weekly table per archetype.
window.mcWeekLines = (el, field, opts) => {
  const st = mcState('weekly', 'archetypes');
  if (st === 'error') return mcFail(el, opts.fail);
  if (st !== 'ok') { el.textContent = '—'; return; }
  const names = mcSeries().filter((n) => n !== 'Other' || opts.other);
  const rows = dash.data('weekly').data;
  const weeks = [...new Set(rows.map((r) => r.week))].sort().map(mcDate);
  const series = names.map((n) => ({
    name: n,
    pts: rows.filter((r) => r.archetype === n)
      .map((r) => ({ week: mcDate(r.week), v: r[field] == null ? null : +r[field], days: r.days, games: r.games }))
      .sort((a, b) => a.week - b.week),
  }));
  const vals = series.flatMap((s) => s.pts.map((p) => p.v)).filter((v) => v != null);
  const W = el.clientWidth || 640, H = opts.height || 280, m = { t: 10, r: 14, b: 28, l: 44 };
  el.replaceChildren();
  const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
    .attr('aria-label', opts.label);
  const x = d3.scaleUtc().domain(d3.extent(weeks)).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain(opts.domain || [0, d3.max(vals) * 1.08]).nice().range([H - m.b, m.t]);
  svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.l - m.r)).tickFormat(''))
    .call((g) => g.select('.domain').remove());
  if (opts.ref != null) svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(opts.ref)).attr('y2', y(opts.ref))
    .style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3');
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`)
    .call(d3.axisBottom(x).ticks(Math.max(3, Math.floor(W / 110))).tickFormat(mcDay));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%')));
  const line = d3.line().defined((p) => p.v != null).x((p) => x(p.week)).y((p) => y(p.v));
  const ordered = [...series].sort((a, b) => (a.name === mcFocus) - (b.name === mcFocus));
  for (const s of ordered) {
    const g = svg.append('g').style('opacity', mcOpacity(s.name)).style('cursor', 'pointer')
      .on('click', () => mcSetFocus(s.name));
    g.append('path').attr('d', line(s.pts)).attr('fill', 'none')
      .attr('stroke-width', mcFocus === s.name ? 3 : 2).attr('stroke-dasharray', mcDash(s.name)).style('stroke', mcColor(s.name));
    g.selectAll('circle').data(s.pts.filter((p) => p.v != null)).join('circle')
      .attr('cx', (p) => x(p.week)).attr('cy', (p) => y(p.v)).attr('r', 2.5).style('fill', mcColor(s.name));
  }
  const guide = svg.append('line').attr('y1', m.t).attr('y2', H - m.b)
    .style('stroke', 'var(--cds-chart-reference)').attr('visibility', 'hidden');
  const tip = mcTip(el);
  svg.on('pointermove', (ev) => {
    const [px, py] = d3.pointer(ev, svg.node());
    const t = x.invert(px);
    const i = d3.leastIndex(weeks, (w) => Math.abs(w - t));
    const wk = weeks[i];
    guide.attr('x1', x(wk)).attr('x2', x(wk)).attr('visibility', 'visible');
    const pts = series.map((s) => ({ n: s.name, p: s.pts[i] })).filter((o) => o.p && o.p.v != null)
      .sort((a, b) => b.p.v - a.p.v);
    const days = pts.length ? pts[0].p.days : 7;
    const end = d3.utcDay.offset(wk, days - 1);
    mcTipRows(tip, `Week of ${mcDay(wk)} – ${mcDay(end)}`, pts.map(({ n, p }) => [n, opts.text(p)]));
    tip.place(x(wk), Math.min(py, H - tip.offsetHeight), W);
  }).on('pointerleave', () => { tip.hidden = true; guide.attr('visibility', 'hidden'); });
};

dash.draw('top-lines', (el) => mcWeekLines(el, 'top_share', {
  fail: 'The weekly top-fifth shares did not load.', other: false,
  label: 'Line chart of each archetype’s share of decks in the strongest fifth of matches, by week',
  text: (p) => mcFmt.pct(p.v),
}));

dash.draw('wr-lines', (el) => mcWeekLines(el, 'game_win_rate', {
  fail: 'The weekly win rates did not load.', other: false, ref: 0.5, height: 260,
  label: 'Line chart of each archetype’s non-mirror game win rate by week',
  text: (p) => `${mcFmt.pct(p.v)} of ${mcFmt.int(p.games)} games`,
}));

window.mcRowsInto = (tb, id, cols, cells, limit) => {
  const st = mcState(id);
  if (st !== 'ok') {
    const tr = document.createElement('tr'); const td = document.createElement('td'); td.colSpan = cols;
    td.textContent = st === 'error' ? 'This table did not load.' : '—';
    if (st === 'error') td.className = 'err';
    tr.appendChild(td); tb.replaceChildren(tr); return;
  }
  tb.replaceChildren(...dash.data(id).data.slice(0, limit || 1e9).map((r) => {
    const tr = document.createElement('tr');
    for (const [text, cls, color] of cells(r)) {
      const td = document.createElement('td'); td.textContent = text; if (cls) td.className = cls;
      if (color) { const sw = document.createElement('span'); sw.className = 'sw'; sw.style.background = color; td.prepend(sw); }
      tr.appendChild(td);
    }
    return tr;
  }));
};

dash.draw('arch-rows', (tb) => {
  const f = mcFmt, dash_ = '—';
  mcRowsInto(tb, 'archetypes', 11, (r) => [
    [r.archetype, '', r.tracked ? mcColor(r.archetype) : 'var(--cds-chart-muted)'],
    [f.pct(r.share), 'num'],
    [r.last7_share == null ? dash_ : f.pct(r.last7_share), 'num'],
    [f.pct(r.peak_share), 'num'],
    [mcDay(mcDate(r.peak_week)), ''],
    [mcDay(mcDate(r.first_seen)), ''],
    [r.game_win_rate == null ? dash_ : f.pct(r.game_win_rate), 'num'],
    [r.last7_game_win_rate == null ? dash_ : f.pct(r.last7_game_win_rate), 'num'],
    [f.int(r.teams), 'num'],
    [r.best_team ?? dash_, ''],
    [r.in_our_pool, r.in_our_pool === 'no' ? 'pool-no' : 'pool-yes'],
  ]);
});

dash.draw('team-rows', (tb) => {
  const f = mcFmt;
  mcRowsInto(tb, 'teams', 8, (r) => [
    [r.team, ''], [r.lb_score == null ? '—' : f.num1(r.lb_score), 'num'],
    [f.int(r.matches), 'num'], [f.pct(r.match_win_rate), 'num'],
    [r.deck_now ?? '—', ''], [r.season_main, ''],
    [f.int(r.decks_tried), 'num'], [`${mcDay(mcDate(r.first_seen))} – ${mcDay(mcDate(r.last_seen))}`, ''],
  ], 25);
});

dash.draw('mu-chart', (el) => {
  const st = mcState('matchups');
  if (st === 'error') return mcFail(el, 'The matchup table did not load.');
  if (st !== 'ok') { el.textContent = '—'; return; }
  const rows = dash.data('matchups').data;
  const names = [...new Map(rows.map((r) => [r.rank, r.archetype])).entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]);
  const get = (a, b) => rows.find((r) => r.archetype === a && r.opponent === b);
  const W = el.clientWidth || 600;
  el.replaceChildren();
  const svg = d3.select(el).append('svg').attr('width', W).attr('role', 'img')
    .attr('aria-label', 'Heat map of game win rates between the eight most played archetypes of the last two weeks');
  const probe = svg.append('g');
  const widths = names.map((n, i) => probe.append('text').text(`${i + 1}  ${n}`).node().getComputedTextLength());
  probe.remove();
  const narrow = W < 560;
  const labW = narrow ? 0 : Math.ceil(d3.max(widths)) + 12;
  const head = 22;
  const listH = narrow ? names.length * 18 + 8 : 0;
  const cell = Math.max(28, Math.min(64, (W - labW - (narrow ? 20 : 0)) / names.length));
  const H = listH + head + cell * names.length + 4;
  svg.attr('height', H);
  if (narrow) names.forEach((n, i) => svg.append('text').attr('x', 0).attr('y', 14 + i * 18).text(`${i + 1}  ${n}`));
  const top = listH + head;
  names.forEach((n, j) => svg.append('text').attr('x', labW + j * cell + cell / 2).attr('y', listH + 14).attr('text-anchor', 'middle').text(j + 1));
  const tip = mcTip(el);
  names.forEach((a, i) => {
    if (!narrow) svg.append('text').attr('x', 0).attr('y', top + i * cell + cell / 2 + 4).text(`${i + 1}  ${a}`);
    else svg.append('text').attr('x', labW + names.length * cell + 4).attr('y', top + i * cell + cell / 2 + 4).text(i + 1);
    names.forEach((b, j) => {
      const r = get(a, b);
      const x0 = labW + j * cell, y0 = top + i * cell;
      const g = svg.append('g');
      const ok = r && !r.mirror && r.games >= 30 && r.game_win_rate != null;
      const rect = g.append('rect').attr('x', x0 + 1).attr('y', y0 + 1).attr('width', cell - 2).attr('height', cell - 2).attr('rx', 3);
      if (a === b) rect.style('fill', 'var(--cds-chart-muted)').style('fill-opacity', 0.35);
      else if (ok) {
        const wr = +r.game_win_rate;
        rect.style('fill', wr >= 0.5 ? 'var(--color-ok)' : 'var(--color-bad)').style('fill-opacity', Math.min(0.85, 0.08 + Math.abs(wr - 0.5) * 2.2));
      } else rect.style('fill', 'transparent').style('stroke', 'var(--cds-chart-grid)');
      if (ok) g.append('text').attr('class', 'on-cell').attr('x', x0 + cell / 2).attr('y', y0 + cell / 2 + 4)
        .attr('text-anchor', 'middle').text(d3.format('.0%')(r.game_win_rate));
      g.append('rect').attr('x', x0).attr('y', y0).attr('width', cell).attr('height', cell).attr('fill', 'transparent')
        .on('pointermove pointerdown', (ev) => {
          const [px, py] = d3.pointer(ev, el);
          const t = document.createElement('b'); t.textContent = `${a} vs ${b}`;
          const l = document.createElement('div');
          l.textContent = a === b ? 'Mirror match' : ok ? `Wins ${d3.format('.1%')(r.game_win_rate)} of ${d3.format(',')(r.games)} games` : `Only ${r ? r.games : 0} games`;
          tip.replaceChildren(t, l); tip.hidden = false;
          tip.place(px, py + 12, W);
        })
        .on('pointerleave', () => { tip.hidden = true; });
    });
  });
});
