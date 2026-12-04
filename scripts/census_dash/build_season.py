"""Assemble the season dashboard page from season.js and the 7-day page (week_page.html) styles.

    python3 scripts/census_dash/build_season.py   ->  scripts/census_dash/season.html (paste into the dashboard)
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
js = (HERE / "season.js").read_text(encoding="utf-8")
# Colours past the palette repeat; lighten the repeats in the area chart so bands stay apart.
js = js.replace(
    ".style('fill', (s) => mcColor(s.key)).style('fill-opacity', (s) => 0.85 * mcOpacity(s.key))",
    ".style('fill', (s) => mcColor(s.key)).style('fill-opacity', (s) => "
    "(mcSeries().indexOf(s.key) >= dash.colors.length ? 0.45 : 0.85) * mcOpacity(s.key))")
assert "0.45 : 0.85" in js

old = (HERE / "week_page.html").read_text(encoding="utf-8")
style = old[old.index("<style>"):old.index("</style>")]
style += """.mc svg text.on-area { fill: var(--color-bg); font-weight: var(--cds-font-weight-medium); pointer-events: none; }
.mc .lg { font: inherit; color: inherit; background: none; border: 1px solid transparent; border-radius: var(--cds-radius); padding: 2px 6px; cursor: pointer; }
.mc .lg:hover, .mc .lg[aria-pressed="true"] { border-color: var(--color-border-line); }
.mc .chart.area { min-height: 340px; }
"""

LEDE = (HERE / "lede.html").read_text(encoding="utf-8").strip() if (HERE / "lede.html").exists() else \
    "How the decks played by the strongest Playground agents have changed since the Playground opened."


def C(src, field, fmt, tag="span", where=None):
    loc = f'data-where="{where}"' if where else 'data-row="0"'
    return (f'<{tag} class="dash-skeleton" data-draw="cell" data-source="{src}" '
            f'data-field="{field}" {loc} data-fmt="{fmt}">—</{tag}>')


body = f"""
<div class="mc">
  <header id="top">
    <h1>PTCG Playground meta, the season so far</h1>
    <p class="lede" id="lede">{LEDE}</p>
  </header>

  <section class="kpis" id="kpis">
    <div class="card">
      <div class="kpi-label">Matches in the feed</div>
      <div class="kpi-value">{C('summary','matches','int')}</div>
      <div class="kpi-note">{C('summary','games','int')} games over {C('summary','days','int')} days, {C('summary','first_day','date')} – {C('summary','last_day','date')}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Archetypes seen</div>
      <div class="kpi-value">{C('summary','archetypes_seen','int')}</div>
      <div class="kpi-note">{C('summary','tracked_archetypes','int')} reached 3% of decks in some week</div>
    </div>
    <div class="card">
      <div class="kpi-label">First player wins</div>
      <div class="kpi-value">{C('summary','first_player_win_rate','pct')}</div>
      <div class="kpi-note">of games, whole season</div>
    </div>
    <div class="card">
      <div class="kpi-label">Our rank (Scio)</div>
      <div class="kpi-value">{C('summary','our_rank','int')}</div>
      <div class="kpi-note">of {C('summary','ladder_teams','int')} teams at {C('summary','our_score','num1')}; ladder median {C('summary','ladder_median','num1')}</div>
    </div>
  </section>

  <section id="season">
    <h2>Hydrapple, then Dragapult and Excadrill, now Ogerpon</h2>
    <p class="sub">Each band is one archetype's share of all decks played that day; together they make 100%. Archetypes that never reached 3% of decks in a week are grouped as Other. Point at a day to read it, or click a deck here or in any chart to follow it.</p>
    <div class="card">
      <div class="chart area" data-draw="season-area" data-source="share_by_day archetypes"></div>
      <div class="legend" data-draw="legend" data-source="archetypes"></div>
    </div>
  </section>

  <section id="top-fifth">
    <h2>The strongest agents moved to Ogerpon first</h2>
    <p class="sub">Share of decks by week in each day's top fifth of matches, ranked by the weaker agent's rating at the time. Ratings rose all season, so the cut is relative to each day rather than a fixed score.</p>
    <div class="card">
      <div class="chart" data-draw="top-lines" data-source="weekly archetypes"></div>
    </div>
  </section>

  <section id="win-rates">
    <h2>Mega Excadrill ex grew most popular just as it stopped winning</h2>
    <p class="sub">Game win rate by week against other archetypes (mirrors left out); the dashed line is 50%. Weeks with fewer than 100 games for a deck are left out.</p>
    <div class="card">
      <div class="chart" data-draw="wr-lines" data-source="weekly archetypes"></div>
    </div>
  </section>

  <section id="archetypes">
    <h2>Every archetype across the season</h2>
    <p class="sub">“Last 7 days” is the final week in the data. Win rates count only games against a different archetype. “In our PPO pool” says whether run 1's opponent pool had a bot for the deck.</p>
    <div class="card tbl-wrap">
      <table data-source="archetypes" data-row-key="archetype">
        <thead><tr>
          <th data-field="archetype">Archetype</th>
          <th class="num" data-field="share">Season share</th>
          <th class="num" data-field="last7_share">Last 7 days</th>
          <th class="num" data-field="peak_share">Peak week</th>
          <th data-field="peak_week">Peak from</th>
          <th data-field="first_seen">First seen</th>
          <th class="num" data-field="game_win_rate">Game win</th>
          <th class="num" data-field="last7_game_win_rate">Win, last 7 days</th>
          <th class="num" data-field="teams">Teams</th>
          <th data-field="best_team">Highest-rated pilot</th>
          <th data-field="in_our_pool">In our PPO pool</th>
        </tr></thead>
        <tbody data-draw="arch-rows"></tbody>
      </table>
    </div>
  </section>

  <section id="matchups">
    <h2>Matchups now</h2>
    <p class="sub">Game win rate of the row's deck against the column's over the last 14 days, from {C('summary','recent_from','date')}, for the eight decks most played then. Columns are numbered as the rows; cells with fewer than 30 games are blank.</p>
    <div class="card">
      <div class="chart tall" data-draw="mu-chart" data-source="matchups"></div>
    </div>
  </section>

  <section id="teams">
    <h2>Top teams and their decks</h2>
    <p class="sub">Teams with at least 50 matches in the feed, by leaderboard score on Dec 4. “Deck now” is what they played most in the last 14 days; “Decks tried” counts decks they played at least 20 times.</p>
    <div class="card tbl-wrap">
      <table data-source="teams" data-row-key="team">
        <thead><tr>
          <th data-field="team">Team</th>
          <th class="num" data-field="lb_score">Score</th>
          <th class="num" data-field="matches">Matches</th>
          <th class="num" data-field="match_win_rate">Match win</th>
          <th data-field="deck_now">Deck now</th>
          <th data-field="season_main">Main deck all season</th>
          <th class="num" data-field="decks_tried">Decks tried</th>
          <th>In the feed</th>
        </tr></thead>
        <tbody data-draw="team-rows"></tbody>
      </table>
    </div>
  </section>

  <details id="method">
    <summary>How this was made, and what it leaves out</summary>
    <p>Source: Kaggle's public daily Playground episode datasets, one per day since the Playground opened. Each day (about 21 GB of replays) was reduced on Kaggle CPU notebooks to one row per best-of-3 match: the two team names, both 60-card lists and the winner of each game.</p>
    <p>Archetype names come from the full deck list: the Pokémon line the deck runs in the most copies, with evolved and ex lines breaking ties. When that line is not an ex but the deck evolves a Mega ex in multiples, the deck is named after the Mega and the engine goes in brackets, as in Mega Lopunny ex (Dudunsparce).</p>
    <p>The daily feed only carries matches between highly rated agents, so these shares describe the top of the ladder, not the decks an agent at our rating meets. Ratings drift upward over the season, which is why the top fifth is cut per day.</p>
    <p>Weeks run from the season's first day, Sep 29, so each starts on a Tuesday; the last week can be short.</p>
  </details>
</div>
"""

page = ('<meta name="dash-one-writer">\n<meta name="dash-form" content="dashboard">\n'
        + style + "</style>\n" + body + "\n<script>\n" + js + "</script>\n")
(HERE / "season.html").write_text(page, encoding="utf-8")
(HERE / "season_check.js").write_text(page[page.index("<script>") + 8:page.index("</script>")], encoding="utf-8")
print(f"season.html {len(page)} chars")
