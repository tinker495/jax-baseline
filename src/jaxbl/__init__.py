"""jaxbl: Pure-JAX, NN-backend-agnostic reinforcement learning algorithm core."""

from jaxbl.A2C.a2c import A2C
from jaxbl.A2C.impala import IMPALA
from jaxbl.BBF.bbf import BBF
from jaxbl.BBF.hl_gauss_bbf import HL_GAUSS_BBF
from jaxbl.C51.apex_c51 import APE_X_C51
from jaxbl.C51.c51 import C51
from jaxbl.C51.hl_gauss_c51 import HL_GAUSS_C51
from jaxbl.core.checkpoint_store import CheckpointStore, NoOpCheckpointStore
from jaxbl.core.distributed_runtime import (
    DistributedRuntime,
    ImpalaBatch,
    ImpalaRolloutNeed,
)
from jaxbl.core.env_protocols import (
    EnvAdapter,
    EnvInfo,
    EnvironmentLogging,
    EnvironmentMetadata,
    EvaluationContextEnv,
    Observation,
    ObservationSpace,
    PreparedEnvSpec,
    PreparedWorkerEnvSpec,
    SingleEnv,
    VectorizedEnv,
    VectorizedEvalEnv,
    make_env_info,
)
from jaxbl.core.replay_protocol import (
    ApeXReplayFactory,
    ApeXReplayTopology,
    DeviceReplayBuffer,
    LocalReplayNeed,
    PrioritizedReplayBuffer,
    PriorityNeed,
    ReplayBuffer,
    ReplayBufferFactory,
    ReplayWriter,
    SelfPredictionReplayNeed,
    SharedPrioritizedReplayNeed,
    WorkerReplayBufferFactory,
)
from jaxbl.core.runtime_adapters import (
    LoggerRun,
    MetricLogger,
    NoOpLogger,
    NoOpLoggerRun,
)
from jaxbl.CrossQ.crossq import CrossQ
from jaxbl.DDPG.apex_ddpg import APE_X_DDPG
from jaxbl.DDPG.ddpg import DDPG
from jaxbl.DQN.apex_dqn import APE_X_DQN
from jaxbl.DQN.dqn import DQN
from jaxbl.FlashSAC.flashsac import FlashSAC
from jaxbl.FQF.fqf import FQF
from jaxbl.IQN.apex_iqn import APE_X_IQN
from jaxbl.IQN.iqn import IQN
from jaxbl.optim import OptimizerFactory
from jaxbl.PPO.impala_ppo import IMPALA_PPO
from jaxbl.PPO.ppo import PPO
from jaxbl.QRDQN.apex_qrdqn import APE_X_QRDQN
from jaxbl.QRDQN.qrdqn import QRDQN
from jaxbl.SAC.sac import SAC
from jaxbl.SPO.impala_spo import IMPALA_SPO
from jaxbl.SPO.spo import SPO
from jaxbl.SPR.hl_gauss_spr import HL_GAUSS_SPR
from jaxbl.SPR.spr import SPR
from jaxbl.TD3.apex_td3 import APE_X_TD3
from jaxbl.TD3.td3 import TD3
from jaxbl.TD7.td7 import TD7
from jaxbl.TPPO.impala_tppo import IMPALA_TPPO
from jaxbl.TPPO.tppo import TPPO
from jaxbl.TQC.tqc import TQC
from jaxbl.XQC.xqc import XQC

__version__ = "0.1.0.dev0"

__all__ = [
    # On-policy / Actor-Critic
    "A2C",
    "APE_X_C51",
    "APE_X_DDPG",
    "APE_X_DQN",
    "APE_X_IQN",
    "APE_X_QRDQN",
    "APE_X_TD3",
    "BBF",
    "C51",
    # Off-policy continuous (DPG)
    "DDPG",
    # Off-policy discrete (Q-Net)
    "DQN",
    "FQF",
    "HL_GAUSS_BBF",
    "HL_GAUSS_C51",
    "HL_GAUSS_SPR",
    "IMPALA",
    "IMPALA_PPO",
    "IMPALA_SPO",
    "IMPALA_TPPO",
    "IQN",
    "PPO",
    "QRDQN",
    "SAC",
    "SPO",
    "SPR",
    "TD3",
    "TD7",
    "TPPO",
    "TQC",
    "XQC",
    "ApeXReplayFactory",
    "ApeXReplayTopology",
    "CheckpointStore",
    "CrossQ",
    "DeviceReplayBuffer",
    "DistributedRuntime",
    "EnvAdapter",
    "EnvInfo",
    "EnvironmentLogging",
    "EnvironmentMetadata",
    "EvaluationContextEnv",
    "FlashSAC",
    "ImpalaBatch",
    "ImpalaRolloutNeed",
    "LocalReplayNeed",
    "LoggerRun",
    "MetricLogger",
    "NoOpCheckpointStore",
    "NoOpLogger",
    "NoOpLoggerRun",
    # Adapter protocols & helpers
    "Observation",
    "ObservationSpace",
    "OptimizerFactory",
    "PreparedEnvSpec",
    "PreparedWorkerEnvSpec",
    "PrioritizedReplayBuffer",
    "PriorityNeed",
    "ReplayBuffer",
    "ReplayBufferFactory",
    "ReplayWriter",
    "SelfPredictionReplayNeed",
    "SharedPrioritizedReplayNeed",
    "SingleEnv",
    "VectorizedEnv",
    "VectorizedEvalEnv",
    "WorkerReplayBufferFactory",
    "__version__",
    "make_env_info",
]
