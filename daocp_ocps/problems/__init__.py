"""Scenario registry: name -> Scenario class (see common.Scenario)."""

from .atlas import AtlasScenario
from .quadruped_arm import QuadrupedArmScenario
from .quadrotor import QuadrotorScenario
from .go2 import Go2Scenario

PROBLEMS = {
    'atlas': AtlasScenario,
    'quadruped_arm': QuadrupedArmScenario,
    'quadrotor': QuadrotorScenario,
    'go2': Go2Scenario,
}
