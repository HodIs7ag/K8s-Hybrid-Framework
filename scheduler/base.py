from abc import ABC, abstractmethod
from typing import Dict, List

class BaseScheduler(ABC):
    """
    Abstract base class for all schedulers.
    """
    def __init__(self, orchestrator, cluster_state: Dict, k8s_client=None, deployment_manager=None, predictor=None, config: Dict = None):
        self.orchestrator = orchestrator
        self.cluster_state = cluster_state
        self.k8s_client = k8s_client
        self.deployment_manager = deployment_manager
        self.predictor = predictor
        self.config = config

    @abstractmethod
    def make_decisions(self) -> List[Dict]:
        """
        Main method to generate scheduling decisions.
        """
        pass
