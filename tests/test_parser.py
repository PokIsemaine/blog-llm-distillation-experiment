from distill_lab.parser import score_completion


def test_accepts_correct_expression() -> None:
    result = score_completion("<answer>(2 + 3) * 4</answer>", [2, 3, 4], 20)
    assert result.parsed
    assert result.uses_allowed_numbers
    assert result.correct


def test_accepts_equation_with_target_on_right() -> None:
    result = score_completion("<answer>(2 + 3) * 4 = 20</answer>", [2, 3, 4], 20)
    assert result.parsed
    assert result.uses_allowed_numbers
    assert result.correct


def test_rejects_reused_number() -> None:
    result = score_completion("<answer>2 + 2 + 3</answer>", [2, 3], 7)
    assert result.parsed
    assert not result.uses_allowed_numbers
    assert not result.correct


def test_rejects_missing_answer_tag() -> None:
    result = score_completion("2 + 3", [2, 3], 5)
    assert not result.parsed
    assert not result.correct


def test_rejects_code_execution() -> None:
    result = score_completion("<answer>__import__('os').system('id')</answer>", [1], 1)
    assert result.parsed
    assert not result.correct
