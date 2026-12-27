"""ReBot B601-RS single-arm integration on shared RUA Direct/Clean/Hybrid contracts."""

from __future__ import annotations

from dataclasses import replace

from uni_robot_agent.integrations.gripper import GripperOptions


class RebotB601Options(GripperOptions):
    robot_id: str = "follower1"


def add_cli_args(parser) -> None:
    from uni_robot_agent.integrations.gripper import add_gripper_cli_args

    add_gripper_cli_args(parser)
    parser.add_argument(
        "--robot-id",
        default="follower1",
        help="Expected physical B601-RS robot identity (must match the environment service)",
    )


def validate_cli(args) -> None:
    from uni_robot_agent.integrations.gripper import validate_gripper_cli

    if args.action_model_binding not in (None, "rebot_b601_joint"):
        raise ValueError("rebot_b601 supports only the rebot_b601_joint action binding")
    if args.tool_profile == "readonly" and "hybrid" in args.tool_modules:
        raise ValueError("readonly profile cannot enable hybrid actor actions")
    validate_gripper_cli(args)


def get_integration_spec():
    from uni_robot_agent.integrations.episode_tools import (
        EPISODE_MODULE,
        SCENE_MODULE,
        SKILLS_MODULE,
    )
    from uni_robot_agent.integrations.gripper import (
        CLEAN_GRIPPER_MODULE,
        CLEAN_SCENE_MODULE,
        CLEAN_TOOLS,
        DIRECT_TOOLS,
        HYBRID_TOOLS,
        build_gripper_spec,
    )
    from uni_robot_agent.integrations.hybrid import HYBRID_MODULE
    from uni_robot_agent.tools.clean import result_view

    clean_hybrid_tools = (
        CLEAN_GRIPPER_MODULE,
        CLEAN_SCENE_MODULE,
        replace(HYBRID_MODULE, model_view=result_view),
        replace(EPISODE_MODULE, model_view=result_view),
    )

    from . import prompt  # noqa: F401 - register Pure-RGB prompt without hardware imports.
    from .session import create_session

    spec = build_gripper_spec(
        name="rebot_b601",
        create_session=create_session,
        tool_profiles={
            "direct": DIRECT_TOOLS,
            "clean": CLEAN_TOOLS,
            "readonly": (SKILLS_MODULE, SCENE_MODULE, EPISODE_MODULE),
            "hybrid": HYBRID_TOOLS,
            "clean_hybrid": clean_hybrid_tools,
        },
        add_cli_args=add_cli_args,
        validate_cli=validate_cli,
        config_model=RebotB601Options,
    )
    return replace(
        spec,
        execution_mode="replanning",
        allow_automatic_retry=False,
        debug_modules=(),
    )
