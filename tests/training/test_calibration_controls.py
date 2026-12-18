from scripts.controls.vote_and_temperature import empirical_answer_confidence, orient_pair


def test_empirical_confidence_keeps_failed_draws_in_denominator():
    row = {'pred': 'a', 'answer_support': ['a', 'b'], 'answer_counts': [3, 2],
           'sample_count': 8, 'failure_count': 3, 'correct': True}
    assert empirical_answer_confidence(row) == (3 / 8, 1)
    assert empirical_answer_confidence({**row, 'pred': None, 'correct': False}) == (0., 0)


def test_pair_is_oriented_space_minus_text_with_interval_reversed():
    assert orient_pair({'left': 'SFT', 'right': 'Soft', 'mean': .2,
                        'low': .1, 'high': .3}) == (-.2, -.3, -.1)


def test_unconditional_brier_retains_illegal_mass_as_failure():
    from scripts.controls.failure_mass import unconditional_brier

    row = {'probs': [.5, .5], 'observed_probability': .5, 'legal_mass': .4}
    assert abs(unconditional_brier(row) - 1.04) < 1e-12


def test_all_illegal_commit_mass_scores_as_failure():
    from scripts.controls.failure_mass import unconditional_brier

    row = {'probs': [1., 0.], 'observed_probability': 1., 'legal_mass': 0.}
    assert unconditional_brier(row) == 2.


def test_failure_class_can_be_the_top_label_for_corp():
    from scripts.controls.failure_mass import top_label_with_failure

    row = {'pred': 'a', 'conf': .9, 'correct': True, 'legal_mass': .2}
    assert top_label_with_failure(row, 'clutrr') == (.8, 0, True)
    assert top_label_with_failure({**row, 'legal_mass': .9}, 'clutrr') == (.81, 1, False)
