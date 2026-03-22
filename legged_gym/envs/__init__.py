##
# Locomotion environments.
##
# fmt: off
from .base.legged_robot import LeggedRobot
from .solo8.solo8 import Solo8
from .solo8.solo8_config import (
    Solo8FlatCfg,
    Solo8FlatCfgPPO
)
from .go2w.go2w import Go2W
from .go2w.go2w_config import (
    Go2WFlatCfg,
    Go2WFlatCfgPPO
)

# fmt: on

##
# Task registration
##
from legged_gym.utils.task_registry import task_registry

task_registry.register("solo8", Solo8, Solo8FlatCfg, Solo8FlatCfgPPO)
task_registry.register("go2w", Go2W, Go2WFlatCfg, Go2WFlatCfgPPO)