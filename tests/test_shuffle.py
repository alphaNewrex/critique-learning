from critique_retrieval import shuffle

MCR = {
    "question_id": "m/test/0",
    "task": "mcr",
    "options": ["1", "2", "3", "4"],
    "y_true": "3",
    "prompt": "Sort them.\nOption 1: ['a']\nOption 2: ['b']\nOption 3: ['c']\nOption 4: ['d']\nRespond in JSON.",
}
STEAM = {
    "question_id": "s/test/0",
    "task": "steam",
    "options": ["0", "1"],
    "y_true": "0",
    "prompt": 'Is user 7 more likely to buy the game "Cyto" or "Portal"? Respond in JSON.',
}


def test_mcr_shift_moves_options_and_label():
    order = shuffle.orders(MCR)[1]
    variant = shuffle.relabel(MCR, order)
    assert "Option 1: ['b']\nOption 2: ['c']\nOption 3: ['d']\nOption 4: ['a']" in variant["prompt"]
    assert variant["y_true"] == "2"
    assert shuffle.original("2", order, MCR["options"]) == "3"


def test_every_mcr_option_takes_every_position():
    positions = {label: {o.index(label) for o in shuffle.orders(MCR)} for label in MCR["options"]}
    assert all(p == {0, 1, 2, 3} for p in positions.values())


def test_steam_swap_flips_games_and_label():
    order = shuffle.orders(STEAM)[1]
    variant = shuffle.relabel(STEAM, order)
    assert 'the game "Portal" or "Cyto"' in variant["prompt"]
    assert variant["y_true"] == "1"
    assert shuffle.original("1", order, STEAM["options"]) == "0"


def test_vote_breaks_ties_toward_the_first_answer():
    assert shuffle.vote(["2", "3", "3", "2"]) == "2"
    assert shuffle.vote([None, "1", "1", "0"]) == "1"
    assert shuffle.vote([None, None]) is None


def test_ensembles_map_answers_back_before_voting():
    orders = shuffle.orders(MCR)
    records = [{"condition": "c", "question_id": "m/test/0", "task": "mcr", "y_true": "3", "pred": "1", "correct": False}]
    for i, order in enumerate(orders[1:], 1):
        label = MCR["options"][order.index("3")]
        records.append({"condition": f"c~shuffle{i}", "question_id": "m/test/0", "pred": label, "order": order})
        records.append({"condition": f"c~repeat{i}", "question_id": "m/test/0", "pred": "1", "order": MCR["options"]})
    result = shuffle.ensembles(records, "c", {"m/test/0": MCR})["mcr"]["m/test/0"]
    assert result == {"single": False, "shuffle": True, "repeat": False}


def test_repeat_means_average_unchanged_runs_only():
    runs = [{"condition": c, "task": "mcr", "question_id": "q", "correct": hit} for c, hit in
            [("x", True), ("x~repeat1", False), ("x~repeat2", True), ("x~repeat3", True), ("x~shuffle1", False)]]
    partial = [{"condition": "x", "task": "mcr", "question_id": "r", "correct": True}]
    assert shuffle.repeat_means(runs + partial, "x") == {"mcr": {"q": 0.75}}
