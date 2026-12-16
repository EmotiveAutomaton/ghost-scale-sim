"""Independent scalar reconstruction, using no agent or numerical library."""
from math import exp, factorial, fsum, log, sqrt


def shares(matching, event, hit, agent, bonus, menu):
    gaps = [1, 1]
    gaps[hit] = 4 if matching == "unequal" and hit == 0 else 3
    weights = (1, 1.875 if matching == "unequal" else 1)
    total = 3 + sum(w*d*d for w, d in zip(weights, gaps))
    gamma = 4 * exp(-total/20) if agent == "a" else 4
    scores = [0., 0., 0.]
    if menu == "mend":
        information = -0.8 * log(0.8) - 0.2 * log(0.2)
        for i in (0, 1):
            gain = weights[i] * (2*gaps[i] - 1)
            if agent == "b":
                gain = sqrt(total) - sqrt(total - gain)
            scores[i] = gamma * (0.8*gain + information)
    else:
        scores[:2] = [-0.2*gamma] * 2
        if agent in ("c", "d1", "d2"):
            if event == "R":
                scores[0] += bonus
            else:
                scores[1] += bonus/2 if agent == "d2" and hit == 0 else bonus
    mass = [exp(x) for x in scores]
    return [x/fsum(mass) for x in mass]


def observer_accuracy(probabilities, length):
    """Sum maximum joint mass for each unordered count of the three actions."""
    need, kind = [], []
    for push in range(length+1):
        for call in range(length-push+1):
            around = length - push - call
            ways = factorial(length) // (factorial(push)*factorial(call)*factorial(around))
            joint = [ways * p**push * c**call * r**around / 4 for p, c, r in probabilities]
            # Order is R Status, R Belonging, S Status, S Belonging.
            need.append(max(joint[0]+joint[2], joint[1]+joint[3]))
            kind.append(max(joint[0]+joint[1], joint[2]+joint[3]))
    return [fsum(need), fsum(kind)]
