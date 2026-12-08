"""Aitachi-Hand RL environments (MuJoCo ORCA v2 right hand)."""
from gymnasium import register

from .cap_task import AitachiCapEnv
from .coin_task import AitachiCoinEnv
from .free_task import AitachiFreeEnv
from .seq_task import AitachiSeqEnv
from .stick_task import AitachiStickEnv

register(id="AitachiFree-v1", entry_point="envs.free_task:AitachiFreeEnv")
register(id="AitachiSeq-v1", entry_point="envs.seq_task:AitachiSeqEnv")
register(id="AitachiCoin-v1", entry_point="envs.coin_task:AitachiCoinEnv")
register(id="AitachiStick-v1", entry_point="envs.stick_task:AitachiStickEnv")
register(id="AitachiCap-v1", entry_point="envs.cap_task:AitachiCapEnv")

TASKS = {
    "free": "AitachiFree-v1",
    "seq": "AitachiSeq-v1",
    "coin": "AitachiCoin-v1",
    "stick": "AitachiStick-v1",
    "cap": "AitachiCap-v1",
}

__all__ = ["AitachiFreeEnv", "AitachiSeqEnv", "AitachiCoinEnv", "AitachiStickEnv",
           "AitachiCapEnv", "TASKS", "register"]
