"""Scenario registry: name -> Scenario class (see common.Scenario)."""

from .atlas import AtlasScenario
from .quadruped_arm import QuadrupedArmScenario
from .quadrotor import QuadrotorScenario
from .go2 import Go2Scenario
from .quadrotor_agile import QuadrotorChallengingScenario, QuadrotorDaocpWorstScenario

PROBLEMS = {
    'atlas': AtlasScenario,
    'quadruped_arm': QuadrupedArmScenario,
    'quadrotor': QuadrotorScenario,
    'go2': Go2Scenario,
    'quadrotor_challenging': QuadrotorChallengingScenario,
    'quadrotor_daocp_worst': QuadrotorDaocpWorstScenario,
}
