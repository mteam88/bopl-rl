"""Prioritized fictitious self-play over the trainer's frozen banks.

The banks stay: they are a native construct (backend.load_frozen_bank, perm
tags 1..num_banks, the per-bank counters bopl_puffer.h emits) and playing many
opponents at once is what AlphaStar does too. What changed is which opponent a
freed slot receives, and when a slot is freed.

  - choice: league.pfsp.sample over the current pool, weighted by
    f_hard(x) = (1-x)^p where x is OUR draw-aware score against that member.
    When we cannot beat anything in the pool f_hard is degenerate -- it would
    pour every game into the matchup we lose 100-0 -- so the draw falls back to
    f_var, which peaks on coin-flips. league/pfsp.py owns the conventions.
  - retirement: league.pfsp.informative, a Wilson-interval band gate. A matchup
    is retired when it is SETTLED (its whole confidence interval lies outside
    15-85%), not when we happen to be ahead. The games floor (min_games) and
    the step timeout escape hatch are unchanged.

There is no online Elo here any more. Ratings are league/rating.py's job,
measured post-hoc under one fixed condition; a k=16 Elo updated inside the
training loop conflates every condition it ever saw, which is the thing the
league registry exists to avoid.

Draws are real. bopl_puffer.h emits hist_decided_bank_{b} beside
hist_n_bank_{b} / hist_score_bank_{b}, so wins/losses/draws are derived exactly
instead of charging every undecided round as a loss. That mattered: f_hard
would have read a draw-heavy matchup as a hard one and poured CPU into it.

Swaps replace a bank's weights in place while its matches run (the alignment
gate only waits until every environment of the bank has started a match since
the previous swap). The environment therefore drops a match whose opponent
changed mid-match from the pool's per-bank statistics (see bopl_puffer.h).
"""
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from league import pfsp
from pufferlib.selfplay import evict

# AlphaStar switches a main agent from f_hard to f_var when it cannot beat the
# candidates (win rate under ~30%). Read over the whole set: when our best
# score against any pool member is below this, every f_hard weight sits on a
# matchup we learn nothing from, so the draw chases coin-flips instead.
HOPELESS = 0.3

# Under --pfsp-f curriculum, f_curriculum already downweights 0% shutouts while
# prioritizing hard 8-15% fair exploiters (Missile, close-brawl, Magnet). Using
# BAND[0]=0.15 for early bank retirement kicked out every <15% opponent after
# ~min_games (~280 games), starving them to <1% share. Lowering the curriculum
# lower retirement floor to 0.04 still evicts true 0-1% walls while giving
# learnable 8-15% exploiters full bank time.
CURRICULUM_RETIRE_LOW = 0.04


def _retire_band(pool):
    low = pool.get('retire_low')
    if low is None:
        low = CURRICULUM_RETIRE_LOW if pool.get('pfsp_f') == 'curriculum' else pfsp.BAND[0]
    return (float(low), pfsp.BAND[1])

_NEW = dict(step=None, learner_steps=None, games=0, wins=0, draws=0, name='?')
# A run snapshot's candidate name. League members bring their own.
SELF = 'self@%d'
# A run snapshot's file name in pool_dir (_snapshot).
SNAPSHOT = re.compile(r'[0-9]{16}\.bin')


def _thin(entries, max_size):
    """evict() over this run's snapshots; league members are never dropped."""
    snapshots = [e for e in entries if not e.get('permanent')]
    kept = {id(e) for e in evict(snapshots, max_size)}
    return [e for e in entries if e.get('permanent') or id(e) in kept]


def state(pool_dir, bootstrap, banks, historical_per_bank, global_step, *, max_size,
          min_games, snapshot_interval, opp_timeout_steps, pfsp_p, seed, league=(), bank_groups=None,
          window=0):
    """`league` is the committed members this run plays besides its own history.

    Each is dict(name, path). They are PERMANENT candidates: eviction thins the
    run's own snapshots and never touches them, because they are not this run's
    history to forget -- they are the standing population the run is measured
    against, and dropping one would silently narrow the curriculum. max_size
    therefore bounds the snapshots, not the candidate set.

    `bank_groups` names each bank's candidate group (groups()); None is 'all' everywhere.
    """
    if banks < 1 or historical_per_bank < 1 or max_size < 1 or min_games < 1:
        raise ValueError('The pool needs at least one bank, historical game, entry and game per swap')
    if not pfsp_p >= 0:
        raise ValueError('pfsp_p must be non-negative (0 is uniform over candidates)')
    league = [_league_entry(m) for m in league]
    if len({m['name'] for m in league}) != len(league):
        raise ValueError('League candidates must have distinct names')
    bank = dict(cur_opp_path=bootstrap, hist_n=0, hist_wins=0, hist_draws=0,
                pending_opp_path=None, epoch_armed=0, opp_started_step=global_step,
                num_hist_envs=historical_per_bank, last_score_at_swap=0.0, last_epochs_to_align=0)
    pool = dict(pool_dir=str(pool_dir),
                pool=[dict(path=bootstrap, name=SELF % 0, permanent=False)] + league,
                rng=np.random.default_rng(seed), max_size=max_size, min_games=min_games,
                snapshot_interval=snapshot_interval, opp_timeout_steps=opp_timeout_steps,
                num_banks=banks, banks=[dict(bank) for _ in range(banks)], pfsp_p=float(pfsp_p),
                window=int(window),
                # Every opponent this pool ever drew, in order. pfsp.realized over
                # this is the only honest answer to "what curriculum did the
                # learner get"; the intended weights are a wish, not a record.
                picks=[], last_snapshot_step=global_step)
    groups(pool, bank_groups)
    return pool


class CheckedBackend:
    """The pool's backend, failing where the native calls fail silently.

    pufferl_load_frozen_bank (pufferlib.cu) returns void: a missing, short or
    wrong-size file only prints to stderr and the bank keeps its previous
    weights, while the pool records the new opponent and credits its games to
    it. save_weights ignores fwrite's result, so a full disk leaves a truncated
    snapshot that a later swap then fails to load. Both checks are the native
    load's own size condition (`nbytes`: the run's weight file size, the banks'
    too), so they fire only where the native call already failed. Everything
    else is the wrapped backend's.
    """
    def __init__(self, module, nbytes=None):
        self.module, self.nbytes = module, nbytes

    def _check(self, path, what):
        size = os.path.getsize(path) if os.path.isfile(path) else None
        if self.nbytes is not None and size != self.nbytes:
            raise RuntimeError(f'{what} {path}: {size} bytes, the run\'s weights are {self.nbytes}')

    def load_frozen_bank(self, trainer, bank, path):
        self._check(path, f'load_frozen_bank {bank}:')
        return self.module.load_frozen_bank(trainer, bank, path)

    def save_weights(self, trainer, path):
        out = self.module.save_weights(trainer, path)
        self._check(path, 'save_weights:')
        return out

    def __getattr__(self, name):
        return getattr(self.module, name)


def _league_entry(m):
    entry = dict(path=str(m['path']), name=str(m['name']), permanent=True, kind=m.get('kind'))
    if m.get('pinned'):
        entry['pinned'] = True
    if m.get('pinned_bank'):
        entry['pinned_bank'] = True
    return entry


def _exclusive_key(pool):
    """The entry key a `pinned` bank owns exclusively: pinned_bank when any entry carries it, else pinned."""
    return 'pinned_bank' if any(entry.get('pinned_bank') for entry in pool['pool']) else 'pinned'


# A bank's GROUP says which candidates it draws from:
#   all         the whole pool: the run's own snapshots and its league members
#   league      league members only (an exploiter: AlphaStar's exploiters train
#               against the league, never against their own past selves)
#   exploiters  league members of kind exploiter
# AlphaStar's main agent splits its games 35% self-play, 50% PFSP over every past
# player and 15% PFSP over the main exploiters (and the forgotten main players it
# can no longer beat). Here the self-play share is the vector's own learner-vs-
# learner environments and the frozen banks are the rest, so a main with banks
# all,all,all,exploiters gives the exploiters a fixed share of its games instead
# of whatever f_hard leaves them in a pool of dozens of past mains. A group with
# no member in the pool draws from the next wider one (exploiters -> league ->
# all), the way AlphaStar falls back to self-play when a branch is empty.
#   forgotten   AlphaStar's 15% branch itself: the exploiters plus every other
#               candidate (league member or own snapshot) the learner currently
#               scores under FORGOTTEN against - the past players it can no
#               longer beat. Membership moves with the score; empty falls back
#               like exploiters (league -> all).
#   pinned      the run's pinned members only (train.py --pinned-opponents): they
#               play their own kits (bank_kits.py), and while any bank is
#               `pinned` no other group draws them, so their share of the games
#               is the pinned banks' share instead of whatever PFSP pours into
#               members that beat us. Without a pinned bank, pinned members are
#               ordinary candidates of every group (still on their own kits). No
#               fallback: train.py refuses a pinned bank without pinned members.
#               With train.py --pinned-bank NAMES (a sub-list of the pinned
#               members) the pinned banks draw only those, and only those are
#               exclusive to them: the other pinned members stay ordinary
#               candidates of every group, on their own kits (how a main gets a
#               fixed dose of a few specialists without unpinning the rest).
GROUPS = ('all', 'league', 'exploiters', 'forgotten', 'pinned')
FORGOTTEN = 0.5


def groups(pool, spec=None):
    """Set each bank's group from `spec`, one name per bank (None: all 'all')."""
    spec = ['all'] * pool['num_banks'] if spec is None else list(spec)
    if len(spec) != pool['num_banks'] or any(g not in GROUPS for g in spec):
        raise ValueError(f"bank groups must be {pool['num_banks']} of {GROUPS}, got {spec}")
    for bank, group in zip(pool['banks'], spec):
        bank['group'] = group


def candidates(pool, group, table=None):
    """The pool entries a bank of `group` draws from (`forgotten` reads the scores `table`)."""
    key = _exclusive_key(pool)
    if group == 'pinned':
        return [entry for entry in pool['pool'] if entry.get(key)]
    exclusive = any(bank.get('group') == 'pinned' for bank in pool['banks'])
    entries = [entry for entry in pool['pool'] if not (exclusive and entry.get(key))]
    if group == 'forgotten':
        chosen = [entry for entry in entries if entry.get('kind') == 'exploiter'
                  or (table is not None and table.get(entry['path'], 0.5) < FORGOTTEN)]
        if chosen:
            return chosen
        group = 'league'
    if group == 'exploiters':
        chosen = [entry for entry in entries if entry.get('kind') == 'exploiter']
        if chosen:
            return chosen
        group = 'league'
    if group == 'league':
        chosen = [entry for entry in entries if entry.get('permanent')]
        if chosen:
            return chosen
    return entries


def reconcile(pool, ledger, league):
    """Make the pool's league members exactly `league`, keeping everything else.

    A resumed run is given the league as it is NOW: members added since the run
    started join as permanent candidates with an empty record, and members no
    longer named stop being drawn (a bank already playing one finishes that
    matchup; its record stays in the ledger). The run's own snapshots are
    untouched. Returns (added names, dropped names).
    """
    wanted = [_league_entry(m) for m in league]
    if len({m['name'] for m in wanted}) != len(wanted):
        raise ValueError('League candidates must have distinct names')
    by_path = {m['path']: m for m in wanted}
    kept, dropped = [], []
    for entry in pool['pool']:
        if not entry.get('permanent'):
            kept.append(entry)
        elif entry['path'] in by_path:
            entry['kind'] = by_path[entry['path']]['kind']
            entry.pop('pinned', None)
            entry.pop('pinned_bank', None)
            entry.update({k: v for k, v in by_path[entry['path']].items() if k in ('pinned', 'pinned_bank')})
            kept.append(entry)
        else:
            dropped.append(entry['name'])
    held = {entry['path'] for entry in kept}
    added = [m for m in wanted if m['path'] not in held]
    pool['pool'] = kept + added
    for m in added:
        ledger.setdefault(m['path'], dict(step=None, learner_steps=None, games=0, wins=0, draws=0,
                                          name=m['name']))
    return [m['name'] for m in added], dropped


def members(bootstrap, league=()):
    """Ledger of every candidate the run ever held: age and lifetime record against the learner.

    A league member has no step: it is not a snapshot of this run, and reporting
    0 would put it at the origin of the run's own history.
    """
    ledger = {bootstrap: dict(step=0, learner_steps=0, games=0, wins=0, draws=0, name=SELF % 0)}
    for m in league:
        ledger[str(m['path'])] = dict(step=None, learner_steps=None, games=0, wins=0, draws=0,
                                      name=str(m['name']))
    return ledger


def _wld(games, wins, draws):
    return wins, games - wins - draws, draws


def _entry(ledger, path):
    """A ledger row, tolerating a snapshot taken this update that register() has not seen."""
    return ledger.get(path, _NEW)


def credit(pool, flat, ledger):
    """Attribute the window's finished games to each bank's current opponent.

    Call before step(): it scores the same games, then may retire the matchup.
    """
    n = float(flat.get('env/n', 0.0))
    for index, bank in enumerate(pool['banks']):
        games = round(float(flat.get(f'env/hist_n_bank_{index}', 0.0)) * n)
        if not games:
            continue
        # The counters arrive divided by n and are multiplied back out, so each
        # rounds independently; clamp rather than let a one-game rounding
        # disagreement reach pfsp.score_interval as a negative loss count.
        wins = min(games, max(0, round(float(flat.get(f'env/hist_score_bank_{index}', 0.0)) * n)))
        # Undecided rounds and timeouts are draws in the opponent statistic.
        # What they PAY the agent is a separate, deliberate decision (-1).
        decided = min(games, max(wins, round(float(flat.get(f'env/hist_decided_bank_{index}', 0.0)) * n)))
        bank['hist_n'] += games
        bank['hist_wins'] += wins
        bank['hist_draws'] += games - decided
        member = ledger[bank['cur_opp_path']]
        member['games'] += games
        member['wins'] += wins
        member['draws'] += games - decided
        window = int(pool.get('window') or 0)
        if window > 0:
            draws = games - decided
            wg = float(member.get('w_games', 0.0)) + games
            ww = float(member.get('w_wins', 0.0)) + wins
            wd = float(member.get('w_draws', 0.0)) + draws
            if wg > window:
                scale = window / wg
                wg, ww, wd = wg * scale, ww * scale, wd * scale
            member['w_games'], member['w_wins'], member['w_draws'] = wg, ww, wd


def scores(pool, ledger):
    """Our draw-aware score against every current pool member, in [0, 1].

    A member we have never played scores 0.5 (pfsp.score's no-games answer):
    unknown, which is neither hopeless nor mastered. When `window > 0`, reads
    the exponentially windowed recent record instead of lifetime counts so an
    improving from-scratch learner escapes early 0-500 shutouts immediately.
    """
    window = int(pool.get('window') or 0)
    table = {}
    for entry in pool['pool']:
        row = _entry(ledger, entry['path'])
        if window > 0 and row.get('w_games', 0.0) > 0:
            wg, ww, wd = row['w_games'], row['w_wins'], row['w_draws']
            table[entry['path']] = pfsp.score(ww, max(0.0, wg - ww - wd), wd)
        else:
            table[entry['path']] = pfsp.score(*_wld(row['games'], row['wins'], row['draws']))
    return table


def intent(pool, table):
    """(weights, f, used_f_var) for the current candidate set."""
    mode = pool.get('pfsp_f', 'hard')
    if mode == 'curriculum':
        f = lambda x, p=pool['pfsp_p']: pfsp.f_curriculum(x, p)
        return pfsp.weights(table, f), f, False
    # Exclude own snapshots from the HOPELESS check when permanent league
    # members are present: otherwise self@0 (at 0.5) masks a 100-0 league wall.
    permanent = {e['path'] for e in pool['pool'] if e.get('permanent') and e['path'] in table}
    probe = [table[p] for p in permanent] if permanent else list(table.values())
    var = mode == 'var' or (bool(probe) and max(probe) < HOPELESS)
    f = pfsp.f_var if var else (lambda x, p=pool['pfsp_p']: pfsp.f_hard(x, p))
    return pfsp.weights(table, f), f, var


def _snapshot(trainer, backend, pool):
    """Save the learner as a new pool member. Idempotent within one update."""
    path = os.path.join(pool['pool_dir'], f'{int(trainer.global_step):016d}.bin')
    if not any(entry['path'] == path for entry in pool['pool']):
        backend.save_weights(trainer, path)
        pool['pool'].append(dict(path=path, name=SELF % int(trainer.global_step), permanent=False))
        pool['pool'] = _thin(pool['pool'], pool['max_size'])
    pool['last_snapshot_step'] = int(trainer.global_step)
    return path


def prune(pool):
    """Delete this run's snapshot files the pool no longer uses; returns their paths.

    Eviction only thins the candidate list, so without this every snapshot a
    run ever took stayed on disk (2026-10-24: a run that kept outgrowing one
    frozen opponent wrote 7,252 of them, 31 GB in 24 minutes). Call it right
    after pool/state.json is written: --resume restores the pool from that
    file, so a snapshot is safe to delete once neither the saved candidates
    nor a bank (playing it or about to load it) refer to it. Only snapshot
    files in pool_dir are touched: the bootstrap is the run's step-0
    checkpoint, and league members live elsewhere. Files are matched by name,
    so a resume that spells the run directory differently keeps them all.
    """
    live = [entry['path'] for entry in pool['pool']]
    live += [bank[key] for bank in pool['banks'] for key in ('cur_opp_path', 'pending_opp_path')]
    live = {os.path.basename(path) for path in live if path}
    dead = sorted(str(path) for path in Path(pool['pool_dir']).iterdir()
                  if SNAPSHOT.fullmatch(path.name) and path.name not in live)
    for path in dead:
        os.unlink(path)
    return dead


def step(trainer, backend, pool, ledger, epoch):
    """One update of pool bookkeeping: snapshots, retirements, PFSP draws, telemetry."""
    global_step = int(trainer.global_step)

    if (pool['snapshot_interval'] > 0
            and global_step - pool['last_snapshot_step'] >= pool['snapshot_interval']):
        _snapshot(trainer, backend, pool)

    table = scores(pool, ledger)
    for index, bank in enumerate(pool['banks']):
        tag = index + 1
        if bank['pending_opp_path'] is not None:
            if backend.count_aligned(trainer, tag, 0) >= bank['num_hist_envs']:
                backend.load_frozen_bank(trainer, index, bank['pending_opp_path'])
                backend.count_aligned(trainer, tag, 1)
                bank['cur_opp_path'] = bank['pending_opp_path']
                bank['pending_opp_path'] = None
                bank['hist_n'] = bank['hist_wins'] = bank['hist_draws'] = 0
                bank['opp_started_step'] = global_step
                bank['last_epochs_to_align'] = epoch - bank['epoch_armed']
            continue

        retire_band = _retire_band(pool)
        wins, losses, draws = _wld(bank['hist_n'], bank['hist_wins'], bank['hist_draws'])
        settled = bank['hist_n'] >= pool['min_games'] and not pfsp.informative(wins, losses, draws, band=retire_band)
        timed_out = (pool['opp_timeout_steps'] > 0
                     and global_step - bank['opp_started_step'] >= pool['opp_timeout_steps'])
        # Not (or no longer) one of the bank's candidates: the bootstrap in a
        # bank of league members at the start of an exploiter, or a member a
        # resume dropped. Replaced now rather than played out to the timeout.
        drawable = {entry['path']: table[entry['path']] for entry in candidates(pool, bank.get('group', 'all'), table)}
        # A forgotten bank's opponent leaves the group when the learner starts
        # beating it; that is the matchup settling, not staleness (it would
        # otherwise swap every time a score crossed FORGOTTEN).
        stale = bank['cur_opp_path'] not in (
            drawable if bank.get('group') != 'forgotten'
            else {entry['path'] for entry in candidates(pool, 'all')} | set(drawable))
        if not (settled or timed_out or stale):
            continue
        # The pool grows when the learner OUTGREW a matchup -- the whole
        # interval is above the band -- because that is a new curriculum rung.
        # Settling the other way, or merely timing out, is not progress.
        if settled and pfsp.score_interval(wins, losses, draws)[0] > retire_band[1]:
            _snapshot(trainer, backend, pool)
            table = scores(pool, ledger)
            drawable = {entry['path']: table[entry['path']] for entry in candidates(pool, bank.get('group', 'all'), table)}
        _, f, _ = intent(pool, drawable)
        path, = pfsp.sample(pool['rng'], drawable, f, 1)
        pool['picks'].append(path)
        bank['pending_opp_path'] = path
        bank['epoch_armed'] = epoch
        bank['last_score_at_swap'] = pfsp.score(wins, losses, draws)


def _saturation(pool, ledger, table):
    """The four distributions a human needs to see a pool collapsing."""
    paths = [entry['path'] for entry in pool['pool']]
    weights, _, used_f_var = intent(pool, table)
    observed = pfsp.realized(pool['picks'], candidates=paths)
    total = sum(row['games'] for row in ledger.values())
    played = {path: (row['games'] / total if total else 0.0) for path, row in ledger.items()}
    ranked = sorted(played.values(), reverse=True)
    # Before the first draw, and before the first game, the realized
    # distributions are empty rather than collapsed. Reporting 0 entropy and a
    # 0.5 divergence there would read as a saturated pool for the opening
    # stretch of every run, so those are null until there is a sample.
    drawn, staked = bool(pool['picks']), bool(total)
    mode = pool.get('pfsp_f', 'hard')
    f_label = 'curriculum' if mode == 'curriculum' else ('var' if used_f_var else 'hard')
    return dict(p=pool['pfsp_p'], f=f_label, candidates=len(paths),
                draws=len(pool['picks']), games=total,
                intended=weights, realized=observed, played=played,
                # Intended is what the pool wants NOW; realized is every draw it
                # ever made. A pool whose intention keeps saying "spread" while
                # the draws keep landing on two members holds this high.
                divergence=pfsp.divergence(weights, observed) if drawn else None,
                entropy=dict(intended=pfsp.entropy(weights),
                             realized=pfsp.entropy(observed) if drawn else None,
                             played=pfsp.entropy(played) if staked else None),
                # The blunt collapse signature: games share of the top two
                # opponents, and how many distinct opponents the banks serve.
                played_top2=sum(ranked[:2]) if staked else None,
                serving=len({bank['cur_opp_path'] for bank in pool['banks']}))


def register(pool, ledger, step, learner_steps):
    """Record when snapshots step() just took were made."""
    for entry in pool['pool']:
        ledger.setdefault(entry['path'], dict(step=step, learner_steps=learner_steps,
                                              games=0, wins=0, draws=0, name=entry['name']))


def _member(ledger, path):
    row = ledger[path]
    wins, losses, draws = _wld(row['games'], row['wins'], row['draws'])
    return dict(name=row['name'], step=row['step'], learner_steps=row['learner_steps'],
                games=row['games'],
                winrate=row['wins'] / row['games'] if row['games'] else None,
                score=pfsp.score(wins, losses, draws) if row['games'] else None)


def summary(pool, ledger, saturation=True):
    """The pool's PFSP state for metrics.jsonl.

    saturation=False leaves out the 'pfsp' block, most of the cost: the
    update loop's pre-step summary feeds only events().
    """
    banks = []
    for bank in pool['banks']:
        games = bank['hist_n']
        wins, losses, draws = _wld(games, bank['hist_wins'], bank['hist_draws'])
        banks.append(dict(opponent=ledger[bank['cur_opp_path']]['name'], group=bank.get('group', 'all'), games=games,
                          winrate=bank['hist_wins'] / games if games else None,
                          score=pfsp.score(wins, losses, draws) if games else None,
                          draws=draws,
                          pending=_entry(ledger, bank['pending_opp_path'])['name']
                          if bank['pending_opp_path'] else None,
                          score_at_swap=bank['last_score_at_swap'],
                          epochs_to_align=bank['last_epochs_to_align']))
    games = sum(bank['hist_n'] for bank in pool['banks'])
    wins = sum(bank['hist_wins'] for bank in pool['banks'])
    out = dict(schema=2, size=len(pool['pool']), entries=[_member(ledger, entry['path']) for entry in pool['pool']],
               winrate=wins / games if games else None, banks=banks)
    if not saturation:
        return out
    saturation = _saturation(pool, ledger, scores(pool, ledger))
    # Keyed by candidate NAME, not by step: a league member is not a snapshot of
    # this run and has no step, so a step key could not name one.
    name_of = {path: ledger[path]['name'] for path in ledger}
    # Members the pool has evicted still consumed curriculum; keep them as one
    # number rather than growing every metrics line with the whole ledger (the
    # full distribution is pool/state.json's ledger). `realized` holds every
    # snapshot ever drawn: unpruned it was 33 KB of a 45 KB line 6B steps in,
    # and a 16B run's metrics.jsonl reached 11-14 GB.
    live = {entry['path'] for entry in pool['pool']}
    saturation['intended'] = {name_of.get(path, '?'): share for path, share in saturation['intended'].items()}
    realized = saturation.pop('realized')
    saturation['realized'] = {name_of.get(path, '?'): share for path, share in realized.items() if path in live}
    saturation['realized_evicted'] = sum(share for path, share in realized.items() if path not in live)
    played = saturation.pop('played')
    saturation['played'] = {name_of[path]: share for path, share in played.items() if path in live}
    saturation['played_evicted'] = sum(share for path, share in played.items() if path not in live)
    out['pfsp'] = saturation
    return out


def events(before, after, ledger, learner_steps):
    """pool.jsonl records for what step() changed between two summaries."""
    out = []
    old = {entry['name']: entry for entry in before['entries']}
    new = {entry['name']: entry for entry in after['entries']}
    for name in sorted(new.keys() - old.keys()):
        out.append(dict(event='snapshot', name=name, step=new[name]['step']))
    for name in sorted(old.keys() - new.keys()):
        out.append(dict(event='evicted', **old[name]))
    for index, (was, now) in enumerate(zip(before['banks'], after['banks'])):
        if now['pending'] is not None and was['pending'] is None:
            out.append(dict(event='armed', bank=index, name=now['pending'],
                            score=now['score_at_swap'], games=now['games']))
        if now['opponent'] != was['opponent'] or (was['pending'] is not None and now['pending'] is None):
            retired = next(m for m in ledger.values() if m['name'] == was['opponent'])
            wins, losses, draws = _wld(retired['games'], retired['wins'], retired['draws'])
            out.append(dict(event='loaded', bank=index, name=now['opponent'],
                            epochs_to_align=now['epochs_to_align'],
                            retired=dict(name=was['opponent'], games=retired['games'],
                                         winrate=retired['wins'] / retired['games'] if retired['games'] else None,
                                         score=pfsp.score(wins, losses, draws) if retired['games'] else None)))
    for record in out:
        record.update(learner_steps=learner_steps)
    return out
