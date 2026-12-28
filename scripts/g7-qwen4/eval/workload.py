import hashlib, json, random, re, subprocess, sys, time
TOPICS = ["harbor", "orchard", "railway", "observatory", "bakery", "lighthouse",
          "workshop", "archive", "greenhouse", "foundry", "library", "market"]
ACTORS = ["the keeper", "a surveyor", "the night crew", "an apprentice",
          "the harbormaster", "two clerks", "the gardener", "a cartographer"]
ACTIONS = ["counted the crates twice before dawn", "repaired the brass gauge with care",
           "logged every reading in the blue ledger", "moved the spare parts to the north shelf",
           "checked the tide table against the bell", "sorted the letters by district and year",
           "tightened the canvas over the seedlings", "weighed the ingots and marked each bar"]
DETAILS = ["while rain tapped the skylight", "as gulls circled the chimney",
           "before the first ferry sounded its horn", "with a lantern swinging gently",
           "after the market bell rang twice", "while frost silvered the windowpanes",
           "as the kettle began to sing", "before the ink on the chart had dried"]

def gen_doc(n_sent, seed):
    rng = random.Random(seed)
    out = []
    for i in range(n_sent):
        out.append(f"At the {rng.choice(TOPICS)}, {rng.choice(ACTORS)} "
                   f"{rng.choice(ACTIONS)} {rng.choice(DETAILS)}. "
                   f"The entry number {seed * 100000 + i} was signed and filed.")
    return " ".join(out)
