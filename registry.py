"""Four-question module registry and progress board.

Central place to see which sub-problem is implemented and which outputs each
one produces.  The runner imports the module lazily so unfinished questions
never break the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from config import CFG

TeamTag = f"team_{CFG.team.id}"


@dataclass(frozen=True)
class Question:
    """Metadata for one sub-problem.

    Attributes:
        qid: Short identifier, e.g. ``q1``.
        title: Human readable English title.
        entry: Import path of the implementation module.
        outputs: Tuple of deliverable file stems under figures/ and tables/.
        implemented: Whether the entry point exists and is runnable.
    """

    qid: str
    title: str
    entry: str
    outputs: tuple[str, ...] = field(default_factory=tuple)
    implemented: bool = False


REGISTRY: dict[str, Question] = {
    "q1": Question(
        qid="q1",
        title="Acoustic characteristics and classification of sea-surface calls",
        entry="code.q1_classify",
        outputs=(
            "figures/fig_q1_cm.png",
            "tables/tab_q1_metrics.csv",
            "tables/tab_q1_feature_importance.csv",
            "tables/tab_q1_nonparametric.csv",
        ),
        implemented=True,
    ),
    "q2": Question(
        qid="q2",
        title="Sound-signal propagation degradation and effective range",
        entry="code.q2_decay",
        outputs=(
            "figures/fig_q2_fidelity.png",
            "figures/fig_q2_degradation.png",
            "figures/fig_q2_effective_range.png",
            "figures/fig_q2_sensitivity.png",
            "tables/tab_q2_fidelity.csv",
            "tables/tab_q2_models.csv",
            "tables/tab_q2_effective_range.csv",
            "tables/tab_q2_sensitivity.csv",
        ),
        implemented=True,
    ),
    "q3": Question(
        qid="q3",
        title="Behavioural response models to playback experiments",
        entry="code.q3_response",
        outputs=(
            "figures/fig_q3_response_rates.png",
            "figures/fig_q3_combinations.png",
            "figures/fig_q3_latency.png",
            "figures/fig_q3_effects.png",
            "tables/tab_q3_overall.csv",
            "tables/tab_q3_by_factor.csv",
            "tables/tab_q3_combinations.csv",
            "tables/tab_q3_model_effects.csv",
            "tables/tab_q3_model_fit.csv",
            "tables/tab_q3_latency_models.csv",
            "tables/tab_q3_latency_predictions.csv",
        ),
        implemented=True,
    ),
    "q4": Question(
        qid="q4",
        title="Conservation scenarios and management recommendations",
        entry="code.q4_scenario",
        outputs=(
            "figures/fig_q4_index.png",
            "figures/fig_q4_effective_radius.png",
            "figures/fig_q4_expected_responders.png",
            "figures/fig_q4_sensitivity.png",
            "tables/tab_q4_index_weights.csv",
            "tables/tab_q4_index_components.csv",
            "tables/tab_q4_effective_radius.csv",
            "tables/tab_q4_expected_responders.csv",
            "tables/tab_q4_scenarios.csv",
            "tables/tab_q4_sensitivity.csv",
            "tables/tab_q4_sample_diagnostics.csv",
        ),
        implemented=True,
    ),
}


def progress_board() -> str:
    """Render a plain-text progress overview of the four questions.

    Returns:
        Multi-line string with one row per question.
    """
    header = f"{'Q':<4}{'STATUS':<12}{'MODULE':<24}TITLE"
    rows = [header, "-" * len(header)]
    for q in REGISTRY.values():
        status = "DONE" if q.implemented else "TODO"
        rows.append(f"{q.qid:<4}{status:<12}{q.entry:<24}{q.title}")
    return "\n".join(rows)


def get_runner(qid: str) -> Callable[[], None]:
    """Import and return the ``main`` of a registered question.

    Args:
        qid: Question identifier, e.g. ``q1``.

    Returns:
        The module's ``main`` callable.

    Raises:
        KeyError: If ``qid`` is not registered.
        NotImplementedError: If the question is not implemented yet.
        ImportError: If the module cannot be imported.
    """
    q = REGISTRY.get(qid)
    if q is None:
        raise KeyError(f"unknown question: {qid}")
    if not q.implemented:
        raise NotImplementedError(f"{qid} is not implemented yet")
    from importlib import import_module

    module = import_module(q.entry)
    return module.main


if __name__ == "__main__":
    print(progress_board())
