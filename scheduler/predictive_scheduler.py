import logging
from typing import Dict, List
from scheduler.base import BaseScheduler
from scheduler.utils import iterate_nodes_preferred_order

logger = logging.getLogger(__name__)

class PredictiveAIScheduler(BaseScheduler):
    """
    AI-based scheduler that uses predictions to make proactive decisions.
    """
    def __init__(self, orchestrator, cluster_state: Dict, predictor, deployment_manager=None, config: Dict = None):
        super().__init__(orchestrator, cluster_state, predictor=predictor, deployment_manager=deployment_manager, config=config)
        self.cpu_threshold = self.config.get('cpu_threshold', 80)
        self.memory_threshold = self.config.get('memory_threshold', 85)

    def make_decisions(self) -> List[Dict]:
        """
        Generate proactive scheduling decisions using TimesFM predictions.
        """
        decisions = []
        logger.info("🤖 AI Scheduler: Analyzing predictions for proactive decisions...")
        
        for node_name, node_data in self.cluster_state['nodes'].items():
            predictions = node_data.get('predictions', [])
            if not predictions:
                continue
            
            max_predicted_cpu = max(predictions)
            
            if max_predicted_cpu > self.cpu_threshold:
                logger.info(f"🔮 AI Scheduler: Predicted CPU overload on {node_name}")
                decisions.extend(self._handle_predicted_cpu_overload(node_name, node_data, predictions))
        
        for decision in decisions:
            decision['ai_decision'] = True
            decision['scheduler_type'] = 'ai'
            
        return decisions

    def _handle_predicted_cpu_overload(self, node_name: str, node_data: Dict, predictions: List[float]) -> List[Dict]:
        """Handle predicted CPU overload proactively."""
        decisions = []
        max_predicted_cpu = max(predictions)
        pods_on_node = sorted(
            [(pid, p) for pid, p in self.cluster_state['pods'].items() if p['node'] == node_name],
            key=lambda x: x[1].get('cpu_usage', 0.0),
            reverse=True
        )
        
        for pod_id, pod_data in pods_on_node:
            target = self._find_best_node_for_pod(pod_id, exclude_node=node_name)
            if target:
                decisions.append({
                    'pod_id': pod_id,
                    'action': 'migrate',
                    'source_node': node_name,
                    'target_node': target,
                    'reason': f"Predicted CPU overload: {max_predicted_cpu:.1f}%",
                    'urgency': 'medium',
                    'predicted_cpu': predictions,
                })
                break
        return decisions

    def _find_best_node_for_pod(self, pod_id: str, exclude_node: str = None) -> str:
        """Find the best node to host a pod based on current utilization only (agents-first policy respected)"""
        try:
            pod_data = self.cluster_state['pods'][pod_id]
            # Estimate pod impact based on its observed share on current node
            source_node = pod_data['node']
            pod_cpu_pct = pod_data.get('cpu_usage', 0.0)
            pod_mem_pct = pod_data.get('memory_usage', 0.0)

            best_node = None
            lowest_utilization = float('inf')
            
            for node_id, node_data in iterate_nodes_preferred_order(self.cluster_state, self.orchestrator.node_roles):
                # Skip excluded node (usually current node)
                if node_id == exclude_node:
                    continue
                
                # Calculate current utilization
                cpu_util = node_data['cpu_usage']
                memory_util = node_data['memory_usage']
                # Estimate impact using current observed percentages
                new_cpu_util = cpu_util + pod_cpu_pct
                new_memory_util = memory_util + pod_mem_pct
                
                # Check if node can accommodate pod
                if new_cpu_util < self.cpu_threshold and new_memory_util < self.memory_threshold:
                    # Use weighted score considering both CPU and memory
                    utilization_score = (new_cpu_util * 0.7) + (new_memory_util * 0.3)
                    if utilization_score < lowest_utilization:
                        lowest_utilization = utilization_score
                        best_node = node_id
            
            return best_node
            
        except Exception as e:
            logger.error(f"Error finding best node for pod {pod_id}: {str(e)}")
            return None
