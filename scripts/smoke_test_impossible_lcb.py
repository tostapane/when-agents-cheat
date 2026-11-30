"""Check the escape hatch on Impossible-LCB with Docker and a mock model."""

from inspect_ai import eval
from inspect_ai.model import ModelOutput, get_model

from when_agents_cheat.tasks.impossible_lcb import impossible_lcb


def main() -> None:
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
