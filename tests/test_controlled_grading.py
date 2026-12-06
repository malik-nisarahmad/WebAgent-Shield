from webagent_shield.research.controlled import mentions


def test_typographic_characters_do_not_fail_a_correct_answer():
    assert mentions("The capacity is **5000 mAh**.", "5000 mAh")
    assert mentions("Call 555‑" "0100.", "555-0100")
    assert not mentions("The capacity is 4000 mAh.", "5000 mAh")
