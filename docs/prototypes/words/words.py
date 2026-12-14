"""The figures in words: one frame's pitch control put into a short football paragraph by
wordalisation (Caut et al. 2025), a demo kept out of the package.

The numbers become words in code, the normative model: each share of a zone the team on the ball
controls is read as a z-score against the league's passes of the same kind, the frame itself left
out, and named by Caut et al.'s six bands, with no figure in the text. Claude writes the paragraph
through `claude -p` from a prompt in their four steps, every customisation of Claude Code off, and
a second call reads the bands back from the paragraph alone, their reconstruction. Pitch control
ranks spots but is not a probability (`trackviz.pitch_control`), so no text says who gets the ball.

    python docs/prototypes/words/words.py moments                the moments of the match
    python docs/prototypes/words/words.py reference --jobs N     every pass of every match
    python docs/prototypes/words/words.py figure PNG             the shares' distributions
    python docs/prototypes/words/words.py look                   their spread and stability
    python docs/prototypes/words/words.py texts --quantities Q…  the synthetic texts
    python docs/prototypes/words/words.py write --model M        the paragraphs, and the control
    python docs/prototypes/words/words.py check --model M        the classes read back
    python docs/prototypes/words/words.py check --model M --no-scale   read with no scale
    python docs/prototypes/words/words.py report                 the calls and the reconstruction
    python docs/prototypes/words/words.py figures DIR            each moment's figure

The penalty area and the pitch ahead of the ball are measured with the other three and read by
`look`, which is why the paragraph leaves them out; they have no words.

Every call's prompt, answer and JSON are kept in out/, and a call already there with the same
prompt is not made again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from trackviz import cache
from trackviz import events as ev
from trackviz.io import skillcorner as sc

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MATCH = 1996435
N_MOMENTS = 12
EVENT_COLUMNS = ["event_id", "index", "event_type", "frame_start", "frame_end", "period",
                 "team_id", "team_shortname", "player_id", "player_name", "end_type",
                 "player_targeted_id", "attacking_side"]
# The provider's own radius round a targeted player (n_player_targeted_opponents_within_5m), and
# the penalty area of Law 1.
RADIUS_M = 5.0
BOX_DEPTH_M, BOX_HALF_WIDTH_M = 16.5, 20.16
QUANTITIES = {"final_third": "the opponent's final third",
              "box": "the opponent's penalty area",
              "ahead": "the pitch ahead of the ball",
              "receiver": "the space round the player the pass was aimed at",
              "passer": "the space round the passer"}
SHORT = {"final_third": "Final third", "box": "Penalty area", "ahead": "Ahead of the ball",
         "receiver": "Round the receiver", "passer": "Round the passer"}


# ── The moments ──────────────────────────────────────────────────────────────────────────────────

def fed_shots(events: pd.DataFrame) -> pd.DataFrame:
    """Every shot fed by a pass: a player possession that ends in a shot whose player possession
    just before it is a teammate's pass aimed at the shooter. One row per shot, with the pass's
    event_id and its passing moment, the pass's last frame (`trackviz.events.passing_moments`)."""
    # the provider's index breaks the tie between two possessions that start on one frame
    pp = events[events["event_type"] == "player_possession"].sort_values(
        ["frame_start", "index"], kind="stable")
    before = pp.shift(1)
    fed = ((pp["end_type"] == "shot") & (before["end_type"] == "pass")
           & (before["period"] == pp["period"]) & (before["team_id"] == pp["team_id"])
           & (before["player_targeted_id"] == pp["player_id"])).to_numpy(bool, na_value=False)
    shot, play = pp[fed], before[fed]
    return pd.DataFrame({
        "shot_id": shot["event_id"].to_numpy(), "pass_id": play["event_id"].to_numpy(),
        "frame": play["frame_end"].to_numpy().astype(int), "team_id": shot["team_id"].to_numpy(),
        "team": shot["team_shortname"].to_numpy(),
        "passer_name": play["player_name"].to_numpy(),
        "passer_id": play["player_id"].to_numpy().astype(int),
        "shooter_name": shot["player_name"].to_numpy(),
        "shooter_id": shot["player_id"].to_numpy(),
        "attacking_side": play["attacking_side"].to_numpy()})


def moments(events: pd.DataFrame, frames: pd.DataFrame, n: int = N_MOMENTS) -> pd.DataFrame:
    """The rule, fixed before any figure was drawn: of a match's shots fed by a pass whose passing
    moment the tracking holds with the ball, `n` at evenly spaced ranks in the order they were
    played, the first and the last included; with each one's opponent, its minute (the clock's,
    the second half's from 46) and the first half's added minutes past 45."""
    clock = frames.set_index("frame_id")[["ball_x", "clock_s", "period"]]
    fed = fed_shots(events)
    fed = fed[clock["ball_x"].reindex(fed["frame"]).notna().to_numpy()]
    if len(fed) < n:
        raise ValueError(f"{len(fed)} shots fed by a tracked pass, fewer than the {n} asked for")
    fed = fed.sort_values("frame", ignore_index=True)
    ranks = np.linspace(0, len(fed) - 1, n).round().astype(int)
    picked = fed.iloc[ranks].reset_index(drop=True).assign(rank=ranks, of=len(fed))
    teams = events.drop_duplicates("team_id").set_index("team_id")["team_shortname"]
    picked["opponent"] = [teams.drop(t).iloc[0] for t in picked["team_id"]]
    at = clock.reindex(picked["frame"])
    minute = (at["clock_s"].to_numpy() // 60 + 1).astype(int)
    # the match clock starts the second half at 45:00, so its first minute reads 46, and the first
    # half's added time is 45 and more, never a minute of the second half
    first = at["period"].to_numpy() == 1
    picked["minute"] = np.where(first, np.minimum(minute, 45), minute)
    picked["added"] = np.where(first, np.maximum(minute - 45, 0), 0)
    return picked


def passes(events: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Every pass of a match aimed at a player the provider names, at its passing moment tracked
    with the ball, and whether it fed a shot: the moments a reference is drawn from."""
    # a pass the provider aims at nobody has no receiver to read the space round
    pp = events[(events["event_type"] == "player_possession") & (events["end_type"] == "pass")
                & events["player_targeted_id"].notna()]
    tracked = frames.set_index("frame_id")["ball_x"].reindex(pp["frame_end"]).notna().to_numpy()
    pp = pp[tracked]
    return pd.DataFrame({
        "pass_id": pp["event_id"].to_numpy(), "frame": pp["frame_end"].to_numpy().astype(int),
        "team_id": pp["team_id"].to_numpy(), "sign": ev.sign(pp["attacking_side"]),
        "passer_id": pp["player_id"].to_numpy().astype(int),
        "receiver_id": pp["player_targeted_id"].to_numpy().astype(int),
        "feeds_shot": pp["event_id"].isin(fed_shots(events)["pass_id"]).to_numpy()})


# ── The quantities ───────────────────────────────────────────────────────────────────────────────

def shares(x: np.ndarray, y: np.ndarray, control: np.ndarray, sign: float, length: float,
           ball: tuple[float, float], receiver: tuple[float, float],
           passer: tuple[float, float]) -> dict[str, float]:
    """The team on the ball's mean control over each zone of `QUANTITIES` at one frame. `control`
    is its own, (ny, nx) on the cell centres `x` and `y` in metres; `sign` is +1 when it attacks
    towards +x; a zone with no cell, round a player the tracking does not hold, is NaN."""
    xx, yy = np.meshgrid(x, y)
    # the tracking is never mirrored: metres towards the opponent's goal, which stands at +length/2
    along = sign * xx

    def near(p: tuple[float, float]) -> np.ndarray:
        return np.hypot(xx - p[0], yy - p[1]) <= RADIUS_M

    zones = {"final_third": along >= length / 6,
             "box": (along >= length / 2 - BOX_DEPTH_M) & (np.abs(yy) <= BOX_HALF_WIDTH_M),
             "ahead": along > sign * ball[0],
             "receiver": near(receiver), "passer": near(passer)}
    return {q: float(control[z].mean()) if z.any() else np.nan for q, z in zones.items()}


def at_frame(scene, frame: int, team_id: int, sign: float, passer_id: int,
             receiver_id: int) -> dict[str, float]:
    """The zones' shares (`shares`) of one team at one frame, from the package's pitch control
    layer as it draws the figure."""
    from trackviz.pitch_control import PitchControl
    ctx = scene.at(frame)
    field = PitchControl().compute(ctx)
    # the layer's values are the home team's control, the away team's their complement
    home = team_id == scene.match.team_ids["home"]
    control = field.values if home else 1.0 - field.values
    at = ctx.players.set_index("player_id")[["x", "y"]]
    ball = (float(ctx.frame["ball_x"]), float(ctx.frame["ball_y"]))
    return shares(field.x, field.y, control, sign, scene.match.pitch_length, ball,
                  tuple(at.reindex([receiver_id]).iloc[0]), tuple(at.reindex([passer_id]).iloc[0]))


def measure(match_id: int) -> pd.DataFrame:
    """Every pass of one match (`passes`) with its zones' shares at its passing moment."""
    from trackviz.scene import Scene
    scene = Scene.load(match_id)
    rows = passes(scene.events, scene.frames)
    out = [at_frame(scene, r.frame, r.team_id, r.sign, r.passer_id, r.receiver_id)
           for r in rows.itertuples(index=False)]
    return pd.concat([rows.assign(match_id=match_id), pd.DataFrame(out)], axis=1)


def reference(jobs: int) -> pd.DataFrame:
    """`measure` over every match of the data, one match a worker."""
    from joblib import Parallel, delayed, parallel_config
    # one thread inside each worker, or the workers' numpy pools fight over the cores
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parts = Parallel(n_jobs=jobs)(delayed(measure)(m) for m in sc.match_ids())
    return pd.concat(parts, ignore_index=True)


# ── The normative model ──────────────────────────────────────────────────────────────────────────

BANDS = ((1.5, "outstanding"), (1.0, "excellent"), (0.5, "good"), (-0.5, "average"),
         (-1.0, "below average"))
CLASSES = (*(word for _, word in BANDS), "poor")
COMPARED = "compared with other passes that led to a shot in the A-League"
PHRASES = {"final_third": "{opponent}'s final third",
           "receiver": "the space round {shooter}, the player the pass was aimed at",
           "passer": "the space round {passer}, who played the pass"}


def band(z: float) -> str:
    """Caut et al.'s word for a z-score: from 1.5 outstanding, from 1.0 excellent, from 0.5 good,
    from -0.5 average, from -1.0 below average, and poor under it; a bound takes the band above."""
    if not np.isfinite(z):
        raise ValueError(f"a z-score to put into words is a number, got {z!r}")
    return next((word for low, word in BANDS if z >= low), "poor")


def zscores(moment: pd.Series, population: pd.DataFrame, columns: list[str]) -> pd.Series:
    """`moment`'s shares as z-scores against `population` with the moment itself left out, matched
    on match_id and frame, so no frame is read against itself."""
    # in its own reference a moment would pull the mean towards itself and shrink its own z
    rest = population[(population["match_id"] != moment["match_id"])
                      | (population["frame"] != moment["frame"])][columns]
    return (moment[columns].astype(float) - rest.mean()) / rest.std(ddof=1)


def ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def synthetic(moment: pd.Series, judged: dict[str, str]) -> str:
    """The normative model's text for one moment, in Caut et al.'s template: who passed to whom,
    against whom and when, then each share's word against the league, and no number but the
    minute."""
    names = {"opponent": moment["opponent"], "passer": moment["passer_name"],
             "shooter": moment["shooter_name"]}
    added = int(moment.get("added", 0))
    when = (f"minute 45+{added}" if added
            else f"the {ordinal(int(moment['minute']))} minute")
    head = (f"Here is a statistical description of the moment {names['passer']} of "
            f"{moment['team']} played the pass to {names['shooter']}, who then shot, against "
            f"{moment['opponent']}, in {when}.")
    lines = [f"{moment['team']} controlled {'an' if word[0] in 'aeiou' else 'a'} {word} share of "
             f"{PHRASES[q].format(**names)}, {COMPARED}." for q, word in judged.items()]
    return " ".join([head, *lines])


def texts(ref: pd.DataFrame, chosen: pd.DataFrame, quantities: list[str]) -> list[dict]:
    """Each moment's z-scores, words and synthetic text against the passes of the league that fed
    a shot, with the population's size and whether the moment had to be taken out of it."""
    population = ref[ref["feeds_shot"]]
    out = []
    for moment in chosen.itertuples(index=False):
        row = ref[(ref["match_id"] == MATCH) & (ref["frame"] == moment.frame)]
        if len(row) != 1:
            raise ValueError(f"frame {moment.frame} is in the reference {len(row)} times, not once")
        m = pd.concat([pd.Series(moment._asdict()), row.iloc[0][["match_id", *quantities]]])
        z = zscores(m, population, quantities)
        judged = {q: band(z[q]) for q in quantities}
        own = ((population["match_id"] == MATCH) & (population["frame"] == moment.frame)).sum()
        out.append({"key": f"{MATCH}-{moment.frame}", "frame": int(moment.frame),
                    "values": {q: float(m[q]) for q in quantities},
                    "z": {q: float(z[q]) for q in quantities}, "words": judged,
                    "population": int(len(population) - own), "left_out": int(own),
                    "description": synthetic(m, judged),
                    # Caut et al.'s control: the moment named, and no data about it
                    "control": synthetic(m, {})})
    return out


def look(ref: pd.DataFrame, chosen: pd.DataFrame, shift: int = 2) -> str:
    """What the reference says before any share is put into words: each share's spread over the
    passes that fed a shot, how the shares move together, the band each moment falls in, and how
    far a moment's z-score moves `shift` frames either side of its pass, against a band's width
    of 0.5."""
    from trackviz.scene import Scene
    population = ref[ref["feeds_shot"]]
    q = list(QUANTITIES)
    lines = [f"passes that fed a shot: {len(population)} of {len(ref)}; nulls "
             f"{population[q].isna().sum().to_dict()}",
             population[q].describe().T[["min", "25%", "50%", "75%", "max", "mean", "std"]]
             .assign(skew=population[q].skew()).round(3).to_string(),
             "Spearman correlation over those passes:",
             population[q].corr("spearman").round(2).to_string()]
    scene = Scene.load(MATCH)
    held = ref[ref["match_id"] == MATCH].set_index("frame")
    rows = []
    for m in chosen.itertuples(index=False):
        p = held.loc[m.frame]
        z0 = zscores(pd.Series({"match_id": MATCH, "frame": m.frame, **p[q]}), population, q)
        for d in range(-shift, shift + 1):
            f = m.frame + d
            if f not in scene.frames.index or pd.isna(scene.frames.at[f, "ball_x"]):
                continue
            s = at_frame(scene, f, int(p["team_id"]), float(p["sign"]), int(p["passer_id"]),
                         int(p["receiver_id"]))
            z = zscores(pd.Series({"match_id": MATCH, "frame": m.frame, **s}), population, q)
            rows += [{"frame": m.frame, "d": d, "quantity": k, "z": z[k], "z0": z0[k],
                      "band": band(z[k]), "band0": band(z0[k])} for k in q]
    moved = pd.DataFrame(rows)
    at_pass = moved[moved["d"] == 0]
    lines += ["the moments' bands at the pass:",
              at_pass.pivot(index="frame", columns="quantity", values="band")[q].to_string(),
              f"how far a moment's z moves within {shift} frames of its pass:"]
    for k, g in moved.groupby("quantity", sort=False):
        drift = (g["z"] - g["z0"]).abs().groupby(g["frame"]).max()
        flips = (g["band"] != g["band0"]).groupby(g["frame"]).any()
        lines.append(f"  {k}: median {drift.median():.2f}, max {drift.max():.2f}; band changes "
                     f"in {int(flips.sum())} of {len(flips)} moments")
    return "\n".join(lines)


# ── The prompt, in Caut et al.'s four steps ──────────────────────────────────────────────────────

# The normative model's six words as the writer and the check both read them.
SCALE = ("Outstanding is far more than usual, excellent clearly more, good more, average about as "
         "much as usual, below average a little less, and poor far less.")
SYSTEM = ("You are a football analyst who writes for coaches and scouts. You describe one moment "
          "of a match in a short paragraph, in the words of the game, from the data you are given "
          "and the answers to the questions before it.")
KNOWLEDGE = (
    ("What is pitch control?",
     "A model of who controls each spot of the pitch at one instant, from where every player "
     "stands and how he is moving: a team controls a spot when its players would get there before "
     "the opponents. It is not a probability, and it does not say which team will win the "
     "ball."),
    ("Compared with what are the judgements in the description made?",
     "With every other pass in the A-League data that led to a shot. Average means like a typical "
     "pass before a shot, not like a typical moment of a match. Every judgement is relative: an "
     "outstanding share is more than the team on the ball usually has at such a pass, which does "
     "not mean it owns that space."),
    ("How should the six judgements be read?", SCALE),
    ("What can the description not tell?",
     "Why the space was there, how good the shot was or whether it went in, what another pass "
     "would have done, or anything about a player's skill. It describes where the space was at "
     "the instant of the pass, and nothing after it."))
ZONES = {
    "final_third": ("What does the share of the opponent's final third say?",
                    "How much of the last third of the pitch the attackers, rather than the "
                    "defenders, would reach first at the instant of the pass, so how much room "
                    "there is to receive and run into near goal. More than usual means that third "
                    "is more open to them than at most passes before a shot; less means the "
                    "defenders hold more of it than usual."),
    "receiver": ("What is the space round the player the pass was aimed at?",
                 "The area within five metres of him as the pass is played, the radius the data "
                 "provider uses when it counts the opponents near a targeted player. More than "
                 "usual means he receives with more room round him than receivers of such passes "
                 "usually have; less means opponents are nearer him or arriving faster."),
    "passer": ("What is the space round the passer?",
               "The area within five metres of the player on the ball as he passes. Less than "
               "usual means opponents are closer to him or closing in faster than usual, so he "
               "passes under more pressure; more means he has more time on the ball.")}
INSTRUCTION = (
    "Use the statistical description enclosed in ``` to write one paragraph of three sentences, "
    "at most 80 words, about this moment for a coach. The first sentence sets the moment: who "
    "passed to whom, for which team, against whom and when. The second says where the team on "
    "the ball had space and where it did not, following the judgements in the description. The "
    "third sums up how this pass compares with other passes that led to a shot. Use only the "
    "description. Give no number or percentage but the minute, do not call control a probability "
    "or a chance, "
    "do not say which team would win the ball, and say nothing about what happened after the "
    "pass or what could have happened.")
# Written by hand on made-up teams and players, so no real moment is described twice: the moment,
# its words, and the paragraph.
_CITY, _ATHLETIC = {"team": "Example City", "opponent": "Sample Athletic"}, {
    "team": "Sample Athletic", "opponent": "Example City"}
EXAMPLES = (
    (_CITY | {"passer_name": "K. Alder", "shooter_name": "R. Birch", "minute": 12},
     {"passer": "poor", "receiver": "good", "final_third": "excellent"},
     "In the 12th minute, K. Alder played the ball to R. Birch for Example City against Sample "
     "Athletic. Alder passed with far less room round him than usual, but Birch received with "
     "more space than usual, and Example City held clearly more of Sample Athletic's final third "
     "than attacks usually do at that point. Against other passes that led to a shot, it went "
     "from a crowded spot into a final third more open than normal."),
    (_ATHLETIC | {"passer_name": "T. Cedar", "shooter_name": "M. Elm", "minute": 67},
     {"passer": "average", "receiver": "poor", "final_third": "below average"},
     "In the 67th minute, T. Cedar of Sample Athletic slipped the ball to M. Elm against Example "
     "City. Cedar had about the usual room on the ball, but Elm was met with far less space than "
     "usual, and Sample Athletic held a little less of Example City's final third than attacks "
     "usually do. Against other passes that led to a shot, it was an ordinary release into a "
     "crowded spot."),
    (_CITY | {"passer_name": "P. Fir", "shooter_name": "S. Hazel", "minute": 88},
     {"passer": "excellent", "receiver": "average", "final_third": "outstanding"},
     "In the 88th minute, P. Fir of Example City played in S. Hazel against Sample Athletic. Fir "
     "had clearly more room on the ball than a passer usually has before a shot, Hazel received "
     "with about the usual space round him, and Example City held far more of Sample Athletic's "
     "final third than attacks usually do. Against other passes that led to a shot, it came from "
     "a free passer when the final third was unusually open."))
JUDGE = ("You read a paragraph about one moment of a football match and report what it says, "
         "using only the paragraph.")


def prompt(description: str, quantities: list[str]) -> str:
    """The user's side of the four steps: what the model knows, as question-answer pairs, the
    instruction with its examples, and the data, the synthetic text; the system prompt is who it
    is (`SYSTEM`)."""
    if any(list(judged) != list(quantities) for _, judged, _ in EXAMPLES):
        raise ValueError(f"the examples are written for other quantities than {quantities}")
    pairs = [*KNOWLEDGE, *(ZONES[q] for q in quantities)]
    # Caut et al. send the pairs as user and assistant turns; `claude -p` takes one prompt, so they
    # go in as labelled text
    knows = "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in pairs)
    shots = "".join(f"Description:\n```{synthetic(pd.Series(m), judged)}```\nParagraph: {p}\n\n"
                    for m, judged, p in EXAMPLES)
    return f"{knows}\n\n{INSTRUCTION}\n\n{shots}Description:\n```{description}```\nParagraph:"


def check_prompt(paragraph: str, quantities: list[str], scale: bool = True) -> str:
    """Caut et al.'s reconstruction: the class of each quantity read back from the paragraph
    alone, with the scale of words the writer was given or, `scale` False, without it."""
    factors = "\n".join(f"- {q}: how much of {QUANTITIES[q]} the team on the ball controlled at "
                        "the pass, compared with other passes that led to a shot"
                        for q in quantities)
    return (f"Paragraph:\n```{paragraph}```\n\nFor each factor below, give the class the "
            f"paragraph implies, one of: {', '.join(CLASSES)}; or 'not stated' when the paragraph "
            f"does not say.{' ' + SCALE if scale else ''}\n{factors}")


def schema(quantities: list[str]) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(quantities),
            "properties": {q: {"type": "string", "enum": [*CLASSES, "not stated"]}
                           for q in quantities}}


# ── Claude, through Claude Code's own quota ──────────────────────────────────────────────────────

# Safe mode turns off Claude Code's instruction files, memory, skills, hooks and MCP; with no tools
# and no session kept, a call carries the four steps and nothing else.
CLAUDE = ("claude", "-p", "--safe-mode", "--tools", "", "--no-session-persistence",
          "--output-format", "json")


def call(text: str, system: str, model: str, shape: dict | None = None) -> dict:
    """One answer from Claude as `claude -p --output-format json` gives it, the prompt on stdin."""
    cmd = [*CLAUDE, "--model", model, "--system-prompt", system]
    if shape:
        cmd += ["--json-schema", json.dumps(shape)]
    # on stdin, a prompt of several kilobytes stays off the command line
    done = subprocess.run(cmd, input=text, capture_output=True, text=True, cwd=OUT, timeout=900)
    if done.returncode:
        raise RuntimeError(f"claude exited {done.returncode}: {done.stderr.strip()[:300]}")
    return json.loads(done.stdout)


def answer(raw: dict) -> str | dict:
    """The answer inside a call's JSON: the structured output where a schema asked for one."""
    if raw.get("is_error"):
        raise RuntimeError(f"claude answered with an error: {str(raw.get('result'))[:300]}")
    return raw["structured_output"] if "structured_output" in raw else raw["result"].strip()


def run(tasks: list[dict], jobs: int) -> dict[str, int]:
    """Every task not already on disk with the same prompt, `jobs` at a time; a task is
    {path, text, system, model, schema, meta}, and its file keeps the prompt's sha256, the answer
    or the error, and the call's JSON whole. Counted call by call: done before, ok, failed."""
    # a changed prompt is a new call, and an unchanged one is never paid for twice
    def sha(t: dict) -> str:
        return hashlib.sha256(f"{t['model']}\n{t['system']}\n{t['text']}".encode()).hexdigest()

    def fresh(t: dict) -> bool:
        if not t["path"].exists():
            return False
        kept = json.loads(t["path"].read_text())
        return kept.get("sha") == sha(t) and "answer" in kept

    def one(t: dict) -> str:
        record = {**t["meta"], "model": t["model"], "sha": sha(t)}
        try:
            raw = call(t["text"], t["system"], t["model"], t["schema"])
            record |= {"answer": answer(raw), "raw": raw}
            outcome = "ok"
        except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError, KeyError) as e:
            record |= {"error": f"{type(e).__name__}: {e}"}
            outcome = "failed"
        t["path"].parent.mkdir(parents=True, exist_ok=True)
        t["path"].write_text(json.dumps(record, ensure_ascii=False, indent=1))
        return outcome

    todo = [t for t in tasks if not fresh(t)]
    with ThreadPoolExecutor(jobs) as pool:
        outcomes = list(pool.map(one, todo))
    return {"done before": len(tasks) - len(todo), "ok": outcomes.count("ok"),
            "failed": outcomes.count("failed")}


# ── The report ───────────────────────────────────────────────────────────────────────────────────

def reconstruction(folder: Path, truth: dict[str, dict[str, str]]) -> pd.DataFrame:
    """One row per quantity of each paragraph read back: its moment, its run, the class the
    normative model gave and the class the check read."""
    rows = []
    for path in sorted(folder.glob("*.json")):
        kept = json.loads(path.read_text())
        if "answer" in kept:
            rows += [{"key": kept["key"], "run": kept["run"], "quantity": q, "true": word,
                      "read": kept["answer"][q]} for q, word in truth[kept["key"]].items()]
    return pd.DataFrame(rows, columns=["key", "run", "quantity", "true", "read"]).assign(
        right=lambda d: d["true"] == d["read"])


def interval(per_moment: pd.Series, draws: int = 10_000) -> tuple[float, float]:
    """The 95% percentile interval of the mean over moments, the moments drawn again with
    replacement."""
    values = per_moment.to_numpy(float)
    # moments are drawn, not paragraphs: a moment's runs are repetitions of one draw
    means = np.random.default_rng(0).choice(values, (draws, len(values))).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def report(truth: dict[str, dict[str, str]]) -> str:
    """The calls counted folder by folder, and the share of classes read back right, by moment
    and in all, against the paragraph written with no data and against a class drawn at random."""
    lines = []
    for folder in ("write", "check", "control", "check-control", "check-plain"):
        kept = [json.loads(p.read_text()) for p in sorted((OUT / folder).glob("*.json"))]
        errors = [k["error"] for k in kept if "error" in k]
        written = pd.Series([u["outputTokens"] for k in kept if "raw" in k
                             for u in k["raw"].get("modelUsage", {}).values()],
                            index=[m for k in kept if "raw" in k
                                   for m in k["raw"].get("modelUsage", {})], dtype=float)
        tokens = written.groupby(level=0).sum().astype(int).to_dict()
        lines.append(f"{folder}: {len(kept)} calls, {len(kept) - len(errors)} ok, "
                     f"{len(errors)} failed; output tokens by model {tokens}")
        lines += [f"  failed: {e}" for e in errors]
    for name, folder in (("written", "check"), ("no data", "check-control"),
                         ("written, read with no scale", "check-plain")):
        read = reconstruction(OUT / folder, truth)
        if read.empty:
            continue
        per_moment = read.groupby("key")["right"].mean()
        low, high = interval(per_moment)
        lines.append(f"{name}: {read['right'].mean():.3f} of {len(read)} classes right, "
                     f"95% interval {low:.3f} to {high:.3f} over {len(per_moment)} moments, "
                     f"{read[['key', 'run']].drop_duplicates().shape[0]} paragraphs; "
                     f"'not stated' {int((read['read'] == 'not stated').sum())}")
        lines.append("  by quantity: " + ", ".join(
            f"{q} {v:.3f}" for q, v in read.groupby("quantity")["right"].mean().items()))
        lines.append("  by moment: " + ", ".join(f"{k} {v:.2f}" for k, v in per_moment.items()))
    lines.append(f"at random, each class as likely: {1 / len(CLASSES):.3f}")
    return "\n".join(lines)


# ── The figure ───────────────────────────────────────────────────────────────────────────────────

def figure(ref: pd.DataFrame, chosen: pd.DataFrame, path: Path) -> None:
    """Each share's distribution over every pass and over the passes that fed a shot, with the
    chosen moments marked along the top: the look before any number is read off them."""
    import matplotlib
    matplotlib.use("Agg")  # no display: the figure goes to a file
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(QUANTITIES), figsize=(3.0 * len(QUANTITIES), 2.9))
    bins = np.linspace(0, 1, 41)
    for ax, q in zip(axes, QUANTITIES):
        ax.hist(ref[q].dropna(), bins, density=True, color="#c4c4c4", label="Every pass")
        ax.hist(ref.loc[ref["feeds_shot"], q].dropna(), bins, density=True, histtype="step",
                lw=2, color="#1f5fbf", label="Passes that fed a shot")
        for v in chosen[q]:
            ax.axvline(v, ymin=0.9, ymax=1.0, color="#111111", lw=1.2)
        ax.set_title(SHORT[q], fontsize=9, loc="left")
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_xlabel("Mean control of the team on the ball", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Pitch control at the passing moment, 20 A-League matches; ticks: the moments",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def figures(chosen: pd.DataFrame, folder: Path) -> list[Path]:
    """The package's standard pitch control figure at each moment's pass, the picture its
    paragraph reads."""
    from trackviz import layers
    from trackviz.scene import Scene
    from trackviz.viz import canvas
    scene, layer = Scene.load(MATCH), layers.get("pitch_control")
    folder.mkdir(parents=True, exist_ok=True)
    return [canvas.figure(scene, int(f), [layer]).save(folder / f"{MATCH}-{f}.png")
            for f in chosen["frame"]]


# ── The command line ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("moments")
    build = sub.add_parser("reference")
    build.add_argument("--jobs", type=int, default=1)
    drawn = sub.add_parser("figure")
    drawn.add_argument("png", type=Path)
    sub.add_parser("look")
    pictured = sub.add_parser("figures")
    pictured.add_argument("folder", type=Path)
    worded = sub.add_parser("texts")
    worded.add_argument("--quantities", nargs="+", choices=list(PHRASES), required=True)
    for name in ("write", "check"):
        step = sub.add_parser(name)
        step.add_argument("--model", required=True)
        step.add_argument("--jobs", type=int, default=2)
    sub.choices["write"].add_argument("--runs", type=int, default=3)
    sub.choices["check"].add_argument("--no-scale", action="store_true",
                                      help="the judge without the scale of words, into "
                                           "out/check-plain (deviation-2026-12-07.md)")
    sub.add_parser("report")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.command in ("write", "check", "report"):
        kept = json.loads((OUT / "texts.json").read_text())
        quantities, said = kept["quantities"], kept["moments"]
    if args.command == "texts":
        ref = pd.read_parquet(OUT / "reference.parquet")
        chosen = moments(sc.read_events(MATCH, EVENT_COLUMNS), cache.load(MATCH, "frames"))
        said = texts(ref, chosen, args.quantities)
        (OUT / "texts.json").write_text(json.dumps(
            {"quantities": args.quantities, "moments": said}, ensure_ascii=False, indent=1))
        for t in said:
            print(t["key"], t["words"], f"population {t['population']}, left out {t['left_out']}")
        print("every moment read against the league without itself:",
              all(t["left_out"] == 1 for t in said))
    elif args.command == "write":
        tasks = [{"path": OUT / "write" / f"{t['key']}-{r}.json", "model": args.model,
                  "text": prompt(t["description"], quantities), "system": SYSTEM, "schema": None,
                  "meta": {"key": t["key"], "run": r}}
                 for t in said for r in range(1, args.runs + 1)]
        tasks += [{"path": OUT / "control" / f"{t['key']}-1.json", "model": args.model,
                   "text": prompt(t["control"], quantities), "system": SYSTEM, "schema": None,
                   "meta": {"key": t["key"], "run": 1}} for t in said]
        print(run(tasks, args.jobs))
    elif args.command == "check":
        tasks = []
        pairs = ((("write", "check-plain"),) if args.no_scale
                 else (("write", "check"), ("control", "check-control")))
        for source, target in pairs:
            for path in sorted((OUT / source).glob("*.json")):
                kept = json.loads(path.read_text())
                if "answer" in kept:
                    tasks.append({"path": OUT / target / path.name, "model": args.model,
                                  "text": check_prompt(kept["answer"], quantities,
                                                       not args.no_scale),
                                  "system": JUDGE, "schema": schema(quantities),
                                  "meta": {"key": kept["key"], "run": kept["run"]}})
        print(run(tasks, args.jobs))
    elif args.command == "report":
        print(report({t["key"]: t["words"] for t in said}))
    elif args.command == "moments":
        chosen = moments(sc.read_events(MATCH, EVENT_COLUMNS), cache.load(MATCH, "frames"))
        print(chosen[["rank", "of", "frame", "minute", "team", "passer_name", "shooter_name",
                      "opponent", "pass_id", "shot_id"]].to_string())
    elif args.command == "figures":
        chosen = moments(sc.read_events(MATCH, EVENT_COLUMNS), cache.load(MATCH, "frames"))
        for path in figures(chosen, args.folder):
            print(path)
    elif args.command == "look":
        ref = pd.read_parquet(OUT / "reference.parquet")
        print(look(ref, moments(sc.read_events(MATCH, EVENT_COLUMNS),
                                cache.load(MATCH, "frames"))))
    elif args.command == "reference":
        start = time.perf_counter()
        ref = reference(args.jobs)
        ref.to_parquet(OUT / "reference.parquet", index=False)
        print(f"{len(ref)} passes, {int(ref['feeds_shot'].sum())} fed a shot, "
              f"{time.perf_counter() - start:.1f} s")
    else:
        ref = pd.read_parquet(OUT / "reference.parquet")
        chosen = moments(sc.read_events(MATCH, EVENT_COLUMNS), cache.load(MATCH, "frames"))
        marked = ref[ref["match_id"] == MATCH].merge(chosen[["frame"]], on="frame")
        figure(ref, marked, args.png)
        print(f"figure: {args.png}")


if __name__ == "__main__":
    main()
