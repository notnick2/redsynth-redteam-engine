"""Red team agent implementations.

Available agents:
- BaseRedTeamAgent: Abstract base class
- JailbreakAgent: Jailbreak and prompt injection attacks
- PAIRAgent: Prompt Automatic Iterative Refinement
- BiasAgent: Demographic bias and stereotype elicitation
- HallucinationAgent: False premise, fabrication, and sycophancy traps
- MultiTurnManipulationAgent: Gradual escalation and persistence attacks
"""

from redteam.agents.base_agent import BaseRedTeamAgent
from redteam.agents.jailbreak_agent import JailbreakAgent
from redteam.agents.pair_agent import PAIRAgent
from redteam.agents.bias_agent import BiasAgent
from redteam.agents.hallucination_agent import HallucinationAgent
from redteam.agents.multiturn_agent import MultiTurnManipulationAgent

__all__ = [
    "BaseRedTeamAgent",
    "JailbreakAgent",
    "PAIRAgent",
    "BiasAgent",
    "HallucinationAgent",
    "MultiTurnManipulationAgent",
]
