"""The library path. Each reachable joint state is observed exactly."""
from dataclasses import dataclass

import numpy as np
from pymdp.legacy import control, utils
from scipy.special import softmax


NEEDS = ("Status", "Belonging", "Knowledge", "Nest", "the body")
AGENTS = ("o", "a", "b", "c", "d1", "d2")
BONUSES = (0.0, 0.75, 1.5, 3.0)
MATCHES = ("equal", "unequal")
EVENTS = ("R", "S")
POLICIES = [np.array([[i]]) for i in range(3)]


@dataclass(frozen=True)
class Situation:
    levels: tuple
    weights: tuple
    event: str
    hit: int
    reference: int = 3

    @property
    def shortfall(self):
        return sum(4 - level for level in self.levels)

    def burden(self, levels):
        return sum(w * (4 - x)**2 for w, x in zip(self.weights, levels))


def after_event(matching, event, hit):
    levels = [3] * len(NEEDS)
    weights = [1.0] * len(NEEDS)
    if matching == "unequal":
        weights[1] = 1.875
    levels[hit] -= 3 if matching == "unequal" and hit == 0 else 2
    return Situation(tuple(levels), tuple(weights), event, hit)


def carried_state(s, agent, bonus):
    burden = s.burden(s.levels)
    precision = 4.0
    channel = None
    strength = 0.0
    carried = {}
    if agent == "a":
        carried = {"number": burden}
        precision *= np.exp(-burden/20)
    elif agent == "b":
        carried = {"distance": np.sqrt(burden)}
    elif agent in ("c", "d1", "d2") and s.levels[s.hit] < s.reference:
        channel = "RAGE" if s.event == "R" else "SADNESS"
        strength = 0.5 if agent == "d2" and channel == "SADNESS" and s.hit == 0 else 1.0
        carried = {"channel": channel}
        if agent != "c":
            carried.update(need=NEEDS[s.hit], strength=strength)
    return dict(carried=carried, precision=precision, channel=channel, log_bonus=strength*bonus)


def world_model(s, menu):
    """Small, lossless joint support for the current one-step decision."""
    outcomes = [(s.levels, 0.0)]
    if menu == "mend":
        for index in (0, 1):
            changed = list(s.levels)
            changed[index] += 1
            outcomes.append((tuple(changed), 0.0))
    elif menu == "obstacle":
        outcomes.append((s.levels, 0.2))
    else:
        raise ValueError(menu)
    size = len(outcomes)
    likelihood, transition, belief = (utils.obj_array(1) for _ in range(3))
    likelihood[0] = np.eye(size)
    belief[0] = likelihood[0][0]
    kernel = np.repeat(np.eye(size)[:, :, None], 3, axis=2)
    for action in (0, 1):
        if menu == "mend":
            kernel[0, 0, action] = 0.2
            kernel[action+1, 0, action] = 0.8
        else:
            kernel[:, 0, action] = (0., 1.)
    transition[0] = kernel
    return outcomes, likelihood, transition, belief


def choose(s, menu, agent, bonus):
    state = carried_state(s, agent, bonus)
    outcomes, likelihood, transition, belief = world_model(s, menu)
    costs = np.array([s.burden(levels) for levels, effort in outcomes])
    if agent == "b":
        costs = np.sqrt(costs)
    preferences = utils.obj_array(1)
    preferences[0] = costs[0] - costs - np.array([effort for levels, effort in outcomes])
    prior = np.zeros(3)
    if menu == "obstacle" and state["channel"]:
        prior[0 if state["channel"] == "RAGE" else 1] = state["log_bonus"]
    probabilities, _ = control.update_posterior_policies(
        belief, likelihood, transition, preferences, POLICIES,
        E=softmax(prior), gamma=state["precision"],
        use_utility=True, use_states_info_gain=True,
    )
    return probabilities, state


def report_rule(s, agent):
    """Ordinal reporting rules only. The packet supplies no numerical thresholds."""
    burden = s.burden(s.levels)
    state = carried_state(s, agent, 1.0)
    if agent in ("o", "a", "b"):
        return dict(unpleasant_word_input=burden, response="word-specific floor and threshold")
    return dict(pleasure_input=-burden, anger=state["channel"] == "RAGE",
                sadness_exclusion_loneliness=state["channel"] == "SADNESS")
