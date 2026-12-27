"""Model-facing prompt builder for the single-arm B601-RS Pure-RGB station."""

from uni_robot_agent.context.prompt import Prompt, PromptContext, register_prompt_builder


@register_prompt_builder("rebot_b601")
def build(context: PromptContext) -> Prompt:
    episode = context.episode
    clean = context.tool_profile in {"clean", "clean_hybrid"}
    hybrid = context.tool_profile in {"hybrid", "clean_hybrid"}
    pose_fmt = (
        "XYZ roll/pitch/yaw radians in state and move arguments"
        if clean
        else "wxyz quaternions in state, and XYZ roll/pitch/yaw radians in move arguments"
    )
    cam_names = (
        {cam.name for cam in episode.description.environment.cameras}
        if (episode is not None and episode.description.environment.cameras)
        else {"front", "side"}
    )
    cam_parts = [
        "'front' is a fixed overhead scene camera with the robot base at top-center "
        "facing downward in the image (+X moves down, +Y moves right, -Y moves left)"
    ]
    if "front_low" in cam_names:
        cam_parts.append(
            "'front_low' is a fixed low-angle front scene camera facing back toward the robot base "
            "(image up is +Z, image down is -Z, image right is +Y, image left is -Y, "
            "deeper into the image is -X toward the base)"
        )
    cam_parts.append("'side' is a wrist-mounted camera aligned with the gripper's local +X axis.")
    camera_clause = "Cameras: " + "; ".join(cam_parts) + " "

    prompt = Prompt(
        user=context.task or (episode.instruction if episode else ""),
        system=(
            "You operate the physical robot identified in the environment description "
            "(single arm 'follower'). "
            f"World poses refer to the registered grasp site in metres, {pose_fmt}, "
            "using fixed-axis XYZ Euler angles R = Rz(yaw) @ Ry(pitch) @ Rx(roll). "
            "Base frame axes follow the robot URDF: +X points forward from the base, "
            "+Y points left, and +Z points upward. "
            "The gripper local +X axis in world coordinates is "
            "[cos(yaw)*cos(pitch), sin(yaw)*cos(pitch), -sin(pitch)]: "
            "pitch=0 points horizontally along +X, positive pitch tilts +X downward toward -Z, "
            "and roll rotates about the gripper's local +X axis. "
            + camera_clause
            + "Inspect each motion result before dependent actions. "
            "Never replay an uncertain physical action. "
            "Gripper opening uses 0.0=closed (full closure with native preload) and 1.0=open; "
            "measured opening and drive intent differ when an object blocks the fingers, and "
            "reaching a commanded opening or pose does not prove a grasp. "
            "Do not assume object coordinates; use current observations. "
            "Finish records your completion claim; an operator verifies physical task success."
        ),
        sources=("integrations/rebot_b601/prompt.py",),
    )
    if episode is not None:
        env = episode.description.environment
        prompt = prompt.append(
            system="Environment description:\n" + env.model_dump_json(),
            user=None if clean else "Initial measured state:\n" + episode.state.model_dump_json(),
        )
        if env.cameras and not any(cam.has_calibration for cam in env.cameras):
            prompt = prompt.append(
                system=(
                    "Camera intrinsics and extrinsics are unavailable for this episode. "
                    "A new capture cannot supply them. Use visible relations and measured robot feedback, "
                    "and distinguish inferred coordinates from measurements."
                )
            )
    if hybrid:
        prompt = prompt.append(
            system=(
                "Hybrid mode: actor_act executes bounded closed-loop joint-space policy chunks "
                "on control group 'follower' using the 'front' and 'side' camera views. "
                "Use Direct move/hold commands for coarse positioning, recovery, or phases "
                "outside the policy's demonstrated scope, and inspect fresh observations after each call."
            )
        )
    return prompt
