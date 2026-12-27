from residual_injection.batch.metrics import (
    compute_accuracy,
    extract_boxed_answer,
    extract_final_result,
)


def test_extract_boxed():
    text = r"The answer is \boxed{\dfrac{14}{3}}."
    assert extract_boxed_answer(text) == r"\frac{14}{3}"


def test_extract_final_result():
    assert extract_final_result(r"\boxed{42}") == "42"


def test_compute_accuracy_boxed():
    pred = r"Therefore \boxed{4}."
    assert compute_accuracy(pred, "4")


def test_compute_accuracy_normalize():
    assert compute_accuracy("  Hello. ", "hello")
