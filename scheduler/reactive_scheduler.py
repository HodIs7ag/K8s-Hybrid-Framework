import logging
from typing import Dict, List
from scheduler.base import BaseScheduler
from scheduler.utils import (
    get_current_models_on_node,
    count_replicas_on_node,
    count_model_replicas_on_node,
    get_default_placement_preferred_upgrades,
    can_node_accommodate_upgrade,
    find_deployment_by_model,
    can_node_accommodate_model,
    iterate_nodes_preferred_order,
)

logger = logging.getLogger(__name__)

class ReactiveScheduler(BaseScheduler):
    """
    Rule-based scheduler that reacts to the current state of the cluster.
    """
    def __init__(self, orchestrator, cluster_state: Dict, k8s_client=None, deployment_manager=None, config: Dict = None):
        super().__init__(orchestrator, cluster_state, k8s_client=k8s_client, deployment_manager=deployment_manager, config=config)
        self.decisions_per_iteration = {}
        self.cpu_threshold = self.config.get('cpu_threshold', 80)
        self.memory_threshold = self.config.get('memory_threshold', 85)

    def make_decisions(self) -> List[Dict]:
        """
        Generate scheduling decisions based on current real-time cluster state.
        Follows the hierarchy:
        1. Overload decisions (highest priority)
        2. Underutilization decisions (convergence to default state)
        
        Accumulates decisions per node and applies them after all nodes are inspected.
        """
        all_decisions = {}  # node_id -> decision
        self.decisions_per_iteration.clear()
        
        # Phase 1: Collect overload decisions (highest priority)
        overload_decisions = self._collect_overload_decisions()
        for decision in overload_decisions:
            involved_node = decision.get('source_node') or decision.get('target_node')
            if involved_node and involved_node not in all_decisions:
                all_decisions[involved_node] = decision
                logger.info(f"Overload decision for {involved_node}: {decision['action']}")
        
        # Phase 2: Collect underutilization decisions (only for nodes without overload decisions)
        # But only if the cluster has underutilized nodes
        excluded_nodes = all_decisions.keys()
        has_underutilized_nodes = False
        for node_name, node_data in self.cluster_state['nodes'].items():
            if node_name not in excluded_nodes and node_data['cpu_usage'] < 30:
                has_underutilized_nodes = True
                logger.info(f"Node {node_name} under-utilized ({node_data['cpu_usage']:.1f}% CPU)")
                break
        
        if has_underutilized_nodes:
            underutilization_decisions = self._collect_underutilization_decisions(excluded_nodes)
            for decision in underutilization_decisions:
                # Use 'cluster' as the involved node key for global scaling decisions
                involved_node = 'cluster-scaling'
                if involved_node not in all_decisions:
                    all_decisions[involved_node] = decision
                    logger.info(f"Underutilization decision: {decision['action']} {decision['current_model']} to {decision['replicas']} replicas")
        
        # Return final decisions list
        final_decisions = list(all_decisions.values())
        logger.info(f"Reactive scheduler generated {len(final_decisions)} decisions")
        return final_decisions

    def _collect_overload_decisions(self) -> List[Dict]:
        """Collect overload decisions for all nodes."""
        decisions = []
        
        # Sort nodes by resource usage (highest first for overload handling)
        node_priorities = []
        for node_name, node_data in self.cluster_state['nodes'].items():
            current_cpu = node_data['cpu_usage']
            current_memory = node_data['memory_usage']

            if current_cpu > self.cpu_threshold or current_memory > self.memory_threshold:
                priority = 0
                if current_cpu > self.cpu_threshold:
                    priority = 100 + current_cpu
                elif current_memory > self.memory_threshold:
                    priority = 90 + current_memory
                node_priorities.append((priority, node_name, node_data, current_cpu, current_memory))
        
        node_priorities.sort(reverse=True)
        
        for priority, node_name, node_data, current_cpu, current_memory in node_priorities:
            node_decisions = []
            if current_cpu > self.cpu_threshold:
                logger.warning(f"Node {node_name} exceeding CPU threshold: {current_cpu:.1f}%")
                node_decisions = self._handle_cpu_overload(node_name, node_data)
            elif current_memory > self.memory_threshold:
                logger.warning(f"Node {node_name} exceeding memory threshold: {current_memory:.1f}%")
                node_decisions = self._handle_memory_overload(node_name, node_data)
            
            if node_decisions:
                decisions.extend(node_decisions)
        
        return decisions

    def _collect_underutilization_decisions(self, excluded_nodes: set) -> List[Dict]:
        """Collect underutilization decisions for nodes not already having overload decisions."""
        decisions = []
        
        # Calculate desired total replicas for each model based on default placement
        desired_total_replicas = {}
        for model in self.orchestrator.MODEL_HIERARCHY:
            total_desired = 0
            for node_name, node_data in self.cluster_state['nodes'].items():
                if node_name in excluded_nodes:
                    continue  # Skip nodes with overload decisions
                preferred_models = self.orchestrator.default_placement.get(node_name, {})
                total_desired += preferred_models.get(model, 0)
            desired_total_replicas[model] = total_desired
        
        # Get current total replicas for each model across the cluster
        current_total_replicas = {}
        for model in self.orchestrator.MODEL_HIERARCHY:
            current_count = 0
            for pod_id, pod_data in self.cluster_state['pods'].items():
                pod_name = pod_id.split('/')[-1]
                if pod_name.startswith(f"{model}-deployment"):
                    current_count += 1
            current_total_replicas[model] = current_count
        
        # Generate scaling decisions based on total replica differences
        for model in self.orchestrator.MODEL_HIERARCHY:
            current_total = current_total_replicas.get(model, 0)
            desired_total = desired_total_replicas.get(model, 0)
            
            if current_total != desired_total:
                logger.info(f"Model {model}: current {current_total}, desired {desired_total} total replicas")
                
                if current_total < desired_total:
                    # Scale up
                    decisions.append({
                        'pod_id': f"deployment/{find_deployment_by_model(model)}",
                        'action': 'scale_up',
                        'current_model': model,
                        'target_model': model,
                        'reason': f"Converging to default state: scaling {model} from {current_total} to {desired_total}",
                        'urgency': 'low',
                        'source_node': 'cluster',
                        'target_node': 'cluster',
                        'replicas': desired_total
                    })
                    break  # Only one scaling decision per iteration
                elif current_total > desired_total:
                    # Scale down
                    decisions.append({
                        'pod_id': f"deployment/{find_deployment_by_model(model)}",
                        'action': 'scale_down',
                        'current_model': model,
                        'target_model': model,
                        'reason': f"Converging to default state: scaling {model} from {current_total} to {desired_total}",
                        'urgency': 'low',
                        'source_node': 'cluster',
                        'target_node': 'cluster',
                        'replicas': desired_total
                    })
                    break  # Only one scaling decision per iteration
        
        return decisions

    def _handle_cpu_overload(self, node_name: str, node_data: Dict) -> List[Dict]:
        """Handle current CPU overload using real pod stats only."""
        decisions: List[Dict] = []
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
                    'reason': f"CPU overload: {node_data['cpu_usage']:.1f}%",
                    'urgency': 'high'
                })
                break
        return decisions

    def _handle_memory_overload(self, node_id: str, node_data: Dict) -> List[Dict]:
        """Handle current memory overload on a node"""
        decisions = []
        pods_on_node = sorted(
            [(pid, p) for pid, p in self.cluster_state['pods'].items() if p['node'] == node_id],
            key=lambda x: x[1]['memory_usage'],
            reverse=True
        )
        if pods_on_node:
            pod_id, pod_data = pods_on_node[0]
            target_node = self._find_best_node_for_pod(pod_id, exclude_node=node_id)
            if target_node:
                decisions.append({
                    'pod_id': pod_id,
                    'action': 'migrate',
                    'source_node': node_id,
                    'target_node': target_node,
                    'reason': f'Memory overload: {node_data["memory_usage"]:.1f}%',
                    'urgency': 'high'
                })
        return decisions

    def _handle_underutilization(self, node_id: str, node_data: Dict) -> List[Dict]:
        """
        Handle node under-utilization by converging to the default state.
        """
        logger.info(f"Node {node_id} is under-utilized. Checking for convergence to default state.")
        
        preferred_models = self.orchestrator.default_placement.get(node_id, {})
        if not preferred_models:
            return []

        current_models = get_current_models_on_node(node_id, self.cluster_state, self.orchestrator.MODEL_HIERARCHY)
        current_replica_counts = {model: current_models.count(model) for model in self.orchestrator.MODEL_HIERARCHY}

        # Priority 1: Scale down any model that is not preferred or has too many replicas.
        for model, current_replicas in current_replica_counts.items():
            preferred_replicas = preferred_models.get(model, 0)
            if current_replicas > preferred_replicas:
                logger.info(f"Node {node_id}: Scaling down {model} from {current_replicas} to {preferred_replicas} replicas.")
                return [{
                    'pod_id': f"deployment/{find_deployment_by_model(model)}",
                    'action': 'scale_down',
                    'current_model': model,
                    'target_model': model,
                    'reason': f"Converging to default state on idle node {node_id}",
                    'urgency': 'low',
                    'source_node': node_id,
                    'target_node': node_id,
                    'replicas': preferred_replicas
                }]

        # Priority 2: Scale up any preferred model that has too few replicas.
        for model, preferred_replicas in preferred_models.items():
            current_replicas = current_replica_counts.get(model, 0)
            if current_replicas < preferred_replicas:
                # Check the total number of replicas for this model across the cluster
                total_replicas = sum(
                    1 for pod_id, pod_data in self.cluster_state['pods'].items() 
                    if model in pod_id
                )
                if total_replicas < self.orchestrator.max_replicas_per_model:
                    logger.info(f"Node {node_id}: Scaling up {model} from {current_replicas} to {preferred_replicas} replicas.")
                    return [{
                        'pod_id': f"deployment/{find_deployment_by_model(model)}",
                        'action': 'scale_up',
                        'current_model': model,
                        'target_model': model,
                        'reason': f"Converging to default state on idle node {node_id}",
                        'urgency': 'low',
                        'source_node': node_id,
                        'target_node': node_id,
                        'replicas': preferred_replicas
                    }]

        return []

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
            
            agent_nodes = [
                (n, d) for n, d in self.cluster_state['nodes'].items() 
                if not self.orchestrator.node_roles.get(n, {}).get('master', False)
            ]
            
            avg_agent_cpu = sum(d['cpu_usage'] for _, d in agent_nodes) / len(agent_nodes) if agent_nodes else 0

            nodes_to_consider = iterate_nodes_preferred_order(self.cluster_state, self.orchestrator.node_roles)
            
            if self.orchestrator.prefer_agent_nodes and avg_agent_cpu < self.orchestrator.use_master_threshold:
                nodes_to_consider = [(n, d) for n, d in nodes_to_consider if not self.orchestrator.node_roles.get(n, {}).get('master', False)]

            for node_id, node_data in nodes_to_consider:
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

    def _get_current_replica_distribution(self, deployments: Dict) -> Dict[str, int]:
        """Get current replica counts for each model type"""
        replica_counts = {model: 0 for model in self.orchestrator.MODEL_HIERARCHY}
        
        for dep_name, deployment in deployments.items():
            for model in self.orchestrator.MODEL_HIERARCHY:
                if model in dep_name:
                    replica_counts[model] = deployment.spec.replicas or 0
                    break
        
        return replica_counts
