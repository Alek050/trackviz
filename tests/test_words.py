"""The figures in words (docs/prototypes/words/words.py): the rule that picks the moments and the
shares of a zone each is read by, on cases whose answer is known and on the match."""
import importlib.util
import pathlib
import re

import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("words", ROOT / "docs/prototypes/words/words.py")
words = importlib.util.module_from_spec(spec)
spec.loader.exec_module(words)


def possession(i, team, player, end, target=None, period=1):
    return {"event_id": f"1_{i}", "index": i, "event_type": "player_possession",
            "frame_start": 10 * i, "frame_end": 10 * i + 5, "period": period, "team_id": team,
            "team_shortname": f"T{team}", "player_id": player, "player_name": f"P{player}",
            "end_type": end, "player_targeted_id": target, "attacking_side": "left_to_right"}


def test_a_shot_is_fed_only_by_a_teammates_pass_aimed_at_the_shooter():
    events = pd.DataFrame([
        possession(1, 1, 7, "pass", 9), possession(2, 1, 9, "shot"),          # fed
        possession(3, 2, 4, "pass", 5), possession(4, 2, 6, "shot"),          # aimed elsewhere
        possession(5, 1, 7, "clearance"), possession(6, 1, 9, "shot"),        # no pass before
        possession(7, 2, 4, "pass", 8), possession(8, 1, 8, "shot"),          # the other team's
        possession(9, 1, 7, "pass", 9), possession(10, 1, 9, "shot", period=2)])  # across halves
    fed = words.fed_shots(events)
    assert fed["shot_id"].tolist() == ["1_2"]
    assert (fed["pass_id"].iloc[0], fed["frame"].iloc[0]) == ("1_1", 15)


def test_each_share_reads_the_zone_it_names_on_a_field_split_at_halfway():
    x, y = np.linspace(-52.5, 52.5, 106), np.linspace(-34, 34, 69)
    control = np.broadcast_to((x > 0).astype(float), (len(y), len(x)))
    towards_plus = words.shares(x, y, control, 1.0, 105.0, (0.0, 0.0), (30.0, 0.0), (-30.0, 0.0))
    assert towards_plus == {"final_third": 1.0, "box": 1.0, "ahead": 1.0, "receiver": 1.0,
                            "passer": 0.0}
    towards_minus = words.shares(x, y, control, -1.0, 105.0, (0.0, 0.0), (30.0, 0.0),
                                 (-30.0, 0.0))
    assert (towards_minus["final_third"], towards_minus["box"]) == (0.0, 0.0)
    assert np.isnan(words.shares(x, y, control, 1.0, 105.0, (0.0, 0.0), (np.nan, np.nan),
                                 (0.0, 0.0))["receiver"])


@requires_data
def test_the_moments_spread_over_the_match_from_its_first_fed_shot_to_its_last():
    events = words.sc.read_events(words.MATCH, words.EVENT_COLUMNS)
    frames = words.cache.load(words.MATCH, "frames")
    chosen = words.moments(events, frames)
    fed = words.fed_shots(events)
    tracked = fed[frames.set_index("frame_id")["ball_x"].reindex(fed["frame"]).notna().to_numpy()]
    assert len(chosen) == words.N_MOMENTS == chosen["shot_id"].nunique()
    assert chosen["frame"].is_monotonic_increasing
    assert (chosen["frame"].iloc[0], chosen["frame"].iloc[-1]) == (tracked["frame"].min(),
                                                                   tracked["frame"].max())
    assert set(chosen["shot_id"]) <= set(tracked["shot_id"])
    with pytest.raises(ValueError, match="fewer than"):
        words.moments(events, frames, n=len(tracked) + 1)


def test_a_z_score_on_a_bound_takes_the_band_above_it():
    cases = {2.0: "outstanding", 1.5: "outstanding", 1.49: "excellent", 1.0: "excellent",
             0.5: "good", 0.49: "average", -0.5: "average", -0.51: "below average",
             -1.0: "below average", -1.01: "poor"}
    assert {z: words.band(z) for z in cases} == cases
    with pytest.raises(ValueError, match="is a number"):
        words.band(np.nan)


def test_a_moment_is_read_against_the_population_without_itself():
    population = pd.DataFrame({"match_id": [1, 1, 1, 2], "frame": [10, 20, 30, 10],
                               "q": [0.2, 0.4, 0.6, 1.0]})
    # by hand: without itself the rest is 0.2, 0.4, 0.6, mean 0.4 and sample sd 0.2
    assert words.zscores(population.iloc[3], population, ["q"])["q"] == pytest.approx(3.0)
    # the same frame of another match stays in: 0.4, 0.6, 1.0, mean 2/3 and sd 0.305505
    assert words.zscores(population.iloc[0], population, ["q"])["q"] == pytest.approx(
        -1.52753, abs=1e-5)


def test_the_synthetic_text_is_fixed_by_its_words_and_gives_no_figure_but_the_minute():
    moment = pd.Series({"team": "Made-up FC", "opponent": "Invented United",
                        "passer_name": "A. Passer", "shooter_name": "B. Shooter", "minute": 43})
    text = words.synthetic(moment, {"final_third": "good", "receiver": "poor",
                                    "passer": "average"})
    compared = "compared with other passes that led to a shot in the A-League."
    assert text == (
        "Here is a statistical description of the moment A. Passer of Made-up FC played the pass "
        "to B. Shooter, who then shot, against Invented United, in the 43rd minute. "
        f"Made-up FC controlled a good share of Invented United's final third, {compared} "
        "Made-up FC controlled a poor share of the space round B. Shooter, the player the pass "
        f"was aimed at, {compared} "
        f"Made-up FC controlled an average share of the space round A. Passer, who played the "
        f"pass, {compared}")
    assert re.findall(r"\d+", text) == ["43"]
    assert not re.search(r"probab|chance|win", text, re.IGNORECASE)


def test_the_prompt_runs_the_four_steps_in_order_and_its_examples_keep_the_instruction():
    quantities = ["passer", "receiver", "final_third"]
    text = words.prompt("THE DATA", quantities)
    steps = ["Question: What is pitch control?", words.INSTRUCTION, "Paragraph: In the 12th",
             "```THE DATA```"]
    assert [text.index(s) for s in steps] == sorted(text.index(s) for s in steps)
    assert text.endswith("```THE DATA```\nParagraph:")
    for _, _, paragraph in words.EXAMPLES:
        assert len(paragraph.split()) <= 80
        assert len(re.findall(r"\d+", paragraph)) == 1
        assert not re.search(r"probab|chance", paragraph, re.IGNORECASE)
    with pytest.raises(ValueError, match="other quantities"):
        words.prompt("THE DATA", ["receiver"])
    assert words.SCALE in words.check_prompt("A paragraph.", quantities)
    assert words.SCALE not in words.check_prompt("A paragraph.", quantities, scale=False)


def test_the_first_halfs_added_time_reads_45_and_its_minutes():
    moment = pd.Series({"team": "Made-up FC", "opponent": "Invented United",
                        "passer_name": "A. Passer", "shooter_name": "B. Shooter", "minute": 45,
                        "added": 2})
    assert words.synthetic(moment, {}).endswith("against Invented United, in minute 45+2.")
    assert words.synthetic(moment.drop("added"), {}).endswith("in the 45th minute.")
