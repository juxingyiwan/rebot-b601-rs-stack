"""Prepared episode session enforcing B601-RS identity and motion authorization."""

from __future__ import annotations

from uni_robot_agent.integrations.base import EpisodeOutcome
from uni_robot_agent.integrations.prepared_episode import PreparedEpisodeSession


def validate_episode(session: PreparedEpisodeSession) -> None:
    info = session.episode.description
    meta = info.environment.metadata
    if info.integration != "rebot_b601":
        raise ValueError(f"Expected integration 'rebot_b601', got {info.integration!r}")
    expected_robot = getattr(session.context.args, "robot_id", None)
    if expected_robot and meta.get("robot_id") != expected_robot:
        raise ValueError(
            f"Environment robot_id {meta.get('robot_id')!r} does not match --robot-id {expected_robot!r}"
        )
    if session.context.args.tool_profile != "readonly" and not meta.get("motion_enabled"):
        raise ValueError("Observation-only B601 environment requires --tool-profile readonly")


class RebotB601Session(PreparedEpisodeSession):
    """Enforces external physical task verification and safe-stop outcome tracking."""

    def finalize(self, *, agent_result, error) -> EpisodeOutcome:
        outcome = super().finalize(agent_result=agent_result, error=error)
        stop = outcome.metadata.get("stop", {})
        uncertain = bool(outcome.metadata.get("execution_uncertain")) or stop.get("status") not in {
            "confirmed_idle",
            "not_required",
        }
        self.result = EpisodeOutcome(
            success=None,
            accepted=not uncertain,
            retryable=False,
            failure_category="execution_uncertain" if uncertain else None,
            metadata={**outcome.metadata, "requires_external_task_assessment": True},
        )
        return self.result


def create_session(context) -> RebotB601Session:
    from .action_binding import create_binding

    return RebotB601Session(
        context,
        validate_episode=validate_episode,
        binding_factory=create_binding,
    )
