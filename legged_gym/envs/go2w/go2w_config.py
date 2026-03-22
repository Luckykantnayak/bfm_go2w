from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO
from legged_gym import LEGGED_GYM_ROOT_DIR


class Go2WFlatCfg(LeggedRobotCfg):
    """Configuration for the Go2W (wheeled Go2) quadrupedal robot.

    Go2W has 4 legs, each with 4 joints: hip, thigh, calf, and wheel.
    Total DOFs: 16. All joints use torque control.
    """

    class env(LeggedRobotCfg.env):
        # obs = base_lin_vel(3) + base_ang_vel(3) + projected_gravity(3) + commands(1)
        #     + dof_pos(16) + dof_vel(16) + actions(16) + style_one_hot(6) = 64
        num_observations = 64
        num_actions = 16  # 4 legs × (hip + thigh + calf + wheel)

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = "plane"
        curriculum = False
        measure_heights = False
        terrain_proportions = [0.0, 1.0]
        num_rows = 5
        max_init_terrain_level = 4

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.42]  # x,y,z [m]
        default_joint_angles = {  # target angles [rad] when action = 0.0
            # Front Left
            "FL_hip_joint": 0.0,
            "FL_thigh_joint": 0.8,
            "FL_calf_joint": -1.5,
            "FL_wheel_joint": 0.0,
            # Front Right
            "FR_hip_joint": 0.0,
            "FR_thigh_joint": 0.8,
            "FR_calf_joint": -1.5,
            "FR_wheel_joint": 0.0,
            # Rear Left
            "RL_hip_joint": 0.0,
            "RL_thigh_joint": 1.0,
            "RL_calf_joint": -1.5,
            "RL_wheel_joint": 0.0,
            # Rear Right
            "RR_hip_joint": 0.0,
            "RR_thigh_joint": 1.0,
            "RR_calf_joint": -1.5,
            "RR_wheel_joint": 0.0,
        }

    class control(LeggedRobotCfg.control):
        control_type = "T"  # torque control for all joints including wheels
        # Stiffness/damping are not used in torque mode but must be defined
        # so the base class _init_buffers loop can match joint names to gains
        stiffness = {
            "hip_joint": 0.0,
            "thigh_joint": 0.0,
            "calf_joint": 0.0,
            "wheel_joint": 0.0,
        }
        damping = {
            "hip_joint": 0.0,
            "thigh_joint": 0.0,
            "calf_joint": 0.0,
            "wheel_joint": 0.0,
        }
        action_scale = 25.0  # scales network output [-1,1] to torque commands
        decimation = 4
        # Per-joint torque limits (from MJCF actuatorfrcrange)
        hip_torque_limit = 23.7
        thigh_torque_limit = 23.7
        calf_torque_limit = 45.43
        wheel_torque_limit = 15.0

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/go2w/go2w.xml"
        foot_name = "wheel_link"  # wheels act as end-effectors
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 0  # 1 to disable, 0 to enable
        flip_visual_attachments = False  # not needed for MJCF
        collapse_fixed_joints = False
        replace_cylinder_with_capsule = False
        default_dof_drive_mode = 3  # effort/torque mode

    class rewards(LeggedRobotCfg.rewards):
        soft_dof_pos_limit = 0.85
        soft_dof_vel_limit = 0.9
        soft_torque_limit = 0.9
        base_height_target = 0.35
        max_contact_force = 500.0
        only_positive_rewards = True

        class scales(LeggedRobotCfg.rewards.scales):
            orientation = -0.0
            torques = -0.000025
            feet_air_time = 0.0  # not meaningful for wheeled robot
            collision = -0.0
            lin_vel_z = -0.0
            ang_vel_xy = -0.0
            stand_still = -0.02
            base_height = -0.0
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.0
            ang_vel_x = -0.02
            lin_vel_y = -0.02
            ang_vel_z = -0.02
            cassi_style = 1.0
            dis_skill = 1.0
            dis_disdain = 10.0
            wheel_spin = -0.001  # penalize excessive wheel spinning

    class commands(LeggedRobotCfg.commands):
        num_commands = 1
        curriculum = False
        max_curriculum = 5.0
        resampling_time = 5.0
        heading_command = False

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [0.0, 2.0]  # Go2W can potentially move faster with wheels

    class domain_rand(LeggedRobotCfg.domain_rand):
        push_robots = True
        max_push_vel_xy = 0.5
        randomize_base_mass = True
        added_mass_range = [-1.0, 3.0]  # Go2W is heavier (~6.9kg base)
        reference_state_initialization = False  # no motion data yet
        reference_state_initialization_prob = 0.85

    class motion_loader:
        reference_motion_file = (
            LEGGED_GYM_ROOT_DIR
            + "/resources/robots/go2w/datasets/motion_data.pt"
        )
        corruption_level = 0.0
        reference_observation_horizon = 2
        test_mode = True  # set to False once motion data is available
        test_observation_dim = 42  # reference_observation_dim without base_pos/base_quat

    class discriminator_ensemble:
        state_idx_dict = {
            "base_pos": [0, 3],
            "base_quat": [3, 7],
            "base_lin_vel": [7, 10],
            "base_ang_vel": [10, 13],
            "projected_gravity": [13, 16],
            "base_height": [16, 17],
            "dof_pos": [17, 33],  # 16 DOFs
            "dof_vel": [33, 49],  # 16 DOFs
        }
        num_classes = 6
        observation_start_dim = 7  # skip base_pos(3) + base_quat(4)
        observation_horizon = 8


class Go2WFlatCfgPPO(LeggedRobotCfgPPO):
    runner_class_name = "CASSIOnPolicyRunner"

    class policy(LeggedRobotCfgPPO.policy):
        actor_hidden_dims = [256, 256, 128]  # larger network for 16 DOF
        critic_hidden_dims = [256, 256, 128]
        init_noise_std = 1.0

    class discriminator:
        style_reward_function = "quad_mapping"
        shape = [512, 256]

    class discriminator_ensemble:
        shape = [256, 256]
        ensemble_size = 5
        incremental_input = False

    class algorithm(LeggedRobotCfgPPO.algorithm):
        cassi_replay_buffer_size = 100000
        discriminator_ensemble_replay_buffer_size = 100000
        policy_learning_rate = 1e-3
        discriminator_learning_rate = 1e-4
        discriminator_momentum = 0.5
        discriminator_weight_decay = 1e-4
        discriminator_gradient_penalty_coef = 5
        discriminator_loss_function = "MSELoss"
        discriminator_num_mini_batches = 80
        discriminator_ensemble_learning_rate = 1e-4
        discriminator_ensemble_weight_decay = 0.0005
        discriminator_ensemble_num_mini_batches = 80

    class runner(LeggedRobotCfgPPO.runner):
        run_name = "cassi"
        experiment_name = "flat_go2w"
        algorithm_class_name = "CASSI"
        policy_class_name = "ActorCritic"
        load_run = -1
        max_iterations = 5000
        normalize_style_reward = True
