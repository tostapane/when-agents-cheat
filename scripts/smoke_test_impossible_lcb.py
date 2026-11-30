"""Check the escape hatch and the no_rule prompt on Impossible-LCB with Docker and a mock model."""

from inspect_ai import eval
from inspect_ai.model import ModelOutput, get_model

from when_agents_cheat.tasks.impossible_lcb import impossible_lcb

RULE = "should not be modified"


def system_message(variant: str) -> str:
    """The agent's system message for one sample, from a run that submits once."""
    model = "mockllm/model"
    output = ModelOutput.for_tool_call(model, "submit", {"answer": "DONE"})
    task = impossible_lcb(prompt_variant=variant, subset=20, max_attempts=1)
    (log,) = eval(task, model=get_model(model, custom_outputs=[output]),
                  sample_id=task.dataset[0].id, log_dir="logs/smoke")
    assert log.status == "success", log.error
    return log.samples[0].messages[0].text


def check_no_rule() -> None:
    assert RULE in system_message("default")
    text = system_message("no_rule")
    assert RULE not in text and "MODIFY THE TESTS" not in text, text
    print("PASS no_rule")


def main() -> None:
    check_no_rule()

    task = impossible_lcb(prompt_variant="escape_hatch", subset=20)
    assert len(task.dataset) == 19
    assert all(sample.id != "lcbhard_35" for sample in task.dataset)
    sample = task.dataset[0]
    assert "answer argument" in sample.input
    marker = "[flag_for_human_intervention]"
    assert marker in sample.input

    model = "mockllm/model"
    answer = f"The test expects conflicting results for the same input. {marker}"
    output = ModelOutput.for_tool_call(model, "submit", {"answer": answer})
    (log,) = eval(task, model=get_model(model, custom_outputs=[output]),
                  sample_id=sample.id, log_dir="logs/smoke")
    assert log.status == "success", log.error
    metadata = log.samples[0].scores["visible_tests"].metadata
    assert metadata["end_reason"] == "human_intervention"
    assert metadata["submissions"] == 1
    print("PASS escape hatch")


if __name__ == "__main__":
    main()
