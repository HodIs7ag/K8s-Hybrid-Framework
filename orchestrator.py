import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import json
from typing import Dict, List, Tuple, Optional
import logging
import random
from predictor import TimesFMPredictor
from k8s.client import K8sClient
from k8s.monitoring import ResourceMonitor
from k8s.deployments import DeploymentManager
from scheduler.reactive_scheduler import ReactiveScheduler
from scheduler.predictive_scheduler import PredictiveAIScheduler
import csv


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] - %(message)s',
    handlers=[
        logging.FileHandler("orchestrator.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Constants for replica management
MAX_REPLICAS_PER_MODEL = 3
MODEL_HIERARCHY = ['yolo11n', 'yolo11s', 'yolo11m']  # Lightest to heaviest

class Orchestrator:
    def __init__(self,
                 dataset_path: str,
                 monitoring_interval: int,
                 namespace: str,
                 prefer_agent_nodes: bool,
                 use_master_threshold: float,
                 max_replicas_per_model: int):
        """
        Initialize the Orchestrator
        
        Args:
            dataset_path: Path to Bitbrains and synthetic dataset
            monitoring_interval: Time interval between monitoring checks in seconds
            use_minikube: Whether to use minikube configuration
            max_replicas_per_model: Maximum number of replicas allowed per model type
        """
        self.dataset_path = dataset_path
        self.monitoring_interval = monitoring_interval
        self.namespace = namespace
        self.prefer_agent_nodes = prefer_agent_nodes
        self.use_master_threshold = use_master_threshold
        self.max_replicas_per_model = max_replicas_per_model
        self.MODEL_HIERARCHY = MODEL_HIERARCHY
        self.node_roles: Dict[str, Dict] = {}
        
        # Load configurations from configs.json
        with open('configs.json', 'r') as f:
            self.config = json.load(f)
        
        self.nodes_config = self.config.get('nodes', {})
        self.model_configs = {model['name']: model for model in self.config.get('models', [])}
        
        # Extract default placement and node constraints from the new 'nodes' structure
        self.default_placement = {
            node: config.get('preferred_models', [])
            for node, config in self.nodes_config.items()
        }
        self.node_constraints = {
            node: config.get('constraints', {})
            for node, config in self.nodes_config.items()
        }
        
        # Core mapping for local cluster based on node configuration
        self.core_mapping = {
            # This might need adjustment if you still need a list of nodes for simulation
            # For now, we'll assume it's not critical for the new structure
        }
        
        # Initialize Kubernetes client and monitoring
        try:
            # Current K8sClient takes no constructor arguments
            self.k8s_client = K8sClient()
            self.resource_monitor = ResourceMonitor(self.k8s_client)
            self.deployment_manager = DeploymentManager(self.k8s_client)
            
            # Apply node constraints to existing deployments
            try:
                updated_count = self.deployment_manager.apply_node_constraints_to_existing_deployments(self.namespace)
                if updated_count > 0:
                    logger.info(f"Applied node constraints to {updated_count} existing deployments")
            except Exception as e:
                logger.warning(f"Failed to apply node constraints to existing deployments: {str(e)}")
            
            logger.info("Kubernetes client initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to initialize Kubernetes client: {str(e)}")
            logger.warning("Running in simulation mode")
            self.k8s_client = None
            self.resource_monitor = None
            self.deployment_manager = None
        
        # Initialize TimesFM-based predictor
        try:
            self.predictor = TimesFMPredictor(dataset_path=self.dataset_path)
            logger.info("TimesFM predictor initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to initialize TimesFM predictor: {str(e)}")
            logger.warning("AI prediction will be disabled, using regular scheduling only")
            self.predictor = None
        
        # Initialize cluster state
        self.cluster_state = {
            'nodes': {},  # Node resources and utilization
            'pods': {},   # Pod information and metrics
            'resource_metrics': {},  # Resource utilization tracking
            'predictions': {}  # Store predictions for each node
        }
        
        # Resource thresholds
        self.cpu_threshold = 80  # 80% CPU utilization threshold
        self.memory_threshold = 85  # 85% memory utilization threshold
        
        # Decision history
        self.decision_history = []
        
        # Track decisions per iteration to limit one decision per node (for regular scheduler)
        self.decisions_per_iteration = {}

        # Initialize decision log file
        self.decision_log_filepath = "decisions_log.csv"
        self.csv_headers = [
            'timestamp', 'iteration', 'decision_idx', 'pod_id', 'action', 'urgency',
            'reason', 'source_node', 'target_node', 'current_model', 'target_model',
            'scheduler_type', 'involved_node_id', 'involved_node_current_cpu', 'involved_node_current_memory',
            'involved_node_predicted_cpu_max', 'involved_node_predicted_cpu_avg'
        ]
        
        file_exists = os.path.isfile(self.decision_log_filepath)
        # Create file and write headers if it doesn't exist or is empty
        if not file_exists or os.path.getsize(self.decision_log_filepath) == 0:
            with open(self.decision_log_filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.csv_headers)
            logger.info(f"Initialized decision log file with headers: {self.decision_log_filepath}")
        else:
            logger.info(f"Appending to existing decision log file: {self.decision_log_filepath}")

        logger.info("Orchestrator initialized successfully")
        logger.info("Orchestrator initialized successfully.")

    def monitor_cluster(self) -> Dict:
        """
        Monitor current cluster state including:
        - Node resource utilization (CPU, Memory)
        - Pod resource usage
        - Resource predictions using TimesFM
        
        Returns:
            Dict containing current cluster state
        """
        try:
            # Update cluster state from real Kubernetes cluster or simulation
            self._update_cluster_state()
            
            # Generate TimesFM predictions for each node
            if self.predictor:
                for node_id in list(self.cluster_state['nodes'].keys()):
                    try:
                        # Use the updated predictor interface
                        prediction_data = self.predictor.get_node_predictions(node_id)
                        if prediction_data and 'predictions' in prediction_data:
                            predictions = prediction_data['predictions']
                            timestamps = prediction_data.get('timestamps', [])
                            self.cluster_state['nodes'][node_id]['predictions'] = predictions
                            self.cluster_state['nodes'][node_id]['prediction_timestamps'] = timestamps
                            self.cluster_state['predictions'][node_id] = {
                                'values': predictions,
                                'timestamps': timestamps
                            }
                        else:
                            self.cluster_state['nodes'][node_id]['predictions'] = []
                            self.cluster_state['nodes'][node_id]['prediction_timestamps'] = []
                            self.cluster_state['predictions'][node_id] = {'values': [], 'timestamps': []}
                    except Exception as e:
                        logger.warning(f"Failed to get predictions for node {node_id}: {str(e)}")
                        self.cluster_state['nodes'][node_id]['predictions'] = []
                        self.cluster_state['nodes'][node_id]['prediction_timestamps'] = []
                        self.cluster_state['predictions'][node_id] = {'values': [], 'timestamps': []}
            else:
                # No predictor available
                for node_id in list(self.cluster_state['nodes'].keys()):
                    self.cluster_state['nodes'][node_id]['predictions'] = []
                    self.cluster_state['nodes'][node_id]['prediction_timestamps'] = []
                    self.cluster_state['predictions'][node_id] = {'values': [], 'timestamps': []}
            
            return self.cluster_state
            
        except Exception as e:
            logger.error(f"Error monitoring cluster: {str(e)}")
            raise

    def make_scheduling_decisions(self) -> List[Dict]:
        """
        Makes scheduling decisions using a hybrid approach with proper hierarchy:
        1. Reactive scheduler overload decisions (highest priority)
        2. Proactive AI scheduler overload decisions (medium priority)
        3. Reactive scheduler underutilization decisions (lowest priority)
        
        Accumulates decisions per node to avoid conflicts.
        """
        current_state = self.monitor_cluster()
        all_decisions = {}  # node_id -> decision
        
        # Phase 1: Reactive Scheduler (overload and underutilization)
        reactive_scheduler = ReactiveScheduler(self, current_state, self.k8s_client, self.deployment_manager, self.config)
        reactive_decisions = reactive_scheduler.make_decisions()
        
        # Add reactive decisions to the final decisions map
        for decision in reactive_decisions:
            involved_node = decision.get('source_node') or decision.get('target_node')
            if involved_node and involved_node not in all_decisions:
                all_decisions[involved_node] = decision
                decision['scheduler_type'] = 'reactive'
                logger.info(f"Reactive decision for {involved_node}: {decision['action']} - {decision['reason']}")
        
        # Phase 2: AI Scheduler (only for nodes without reactive overload decisions)
        try:
            if self.predictor:
                ai_scheduler = PredictiveAIScheduler(self, current_state, self.predictor, self.deployment_manager, self.config)
                ai_decisions = ai_scheduler.make_decisions()
                
                # Add AI decisions only for nodes that don't already have reactive overload decisions
                for decision in ai_decisions:
                    involved_node = decision.get('source_node') or decision.get('target_node')
                    if involved_node and involved_node not in all_decisions:
                        # Only add if it's not a low priority underutilization decision from reactive scheduler
                        existing_decision = all_decisions.get(involved_node)
                        if not existing_decision or existing_decision.get('urgency') == 'low':
                            all_decisions[involved_node] = decision
                            decision['scheduler_type'] = 'ai'
                            logger.info(f"AI decision for {involved_node}: {decision['action']} - {decision['reason']}")
        except Exception as e:
            logger.warning(f"AI scheduler failed: {str(e)}")
        
        # Convert to final decisions list
        final_decisions = list(all_decisions.values())
        
        # Log decision summary
        if final_decisions:
            reactive_count = sum(1 for d in final_decisions if d.get('scheduler_type') == 'reactive')
            ai_count = sum(1 for d in final_decisions if d.get('scheduler_type') == 'ai')
            logger.info(f"Final decisions: {len(final_decisions)} total ({reactive_count} reactive, {ai_count} AI)")
        else:
            logger.info("No scheduling decisions needed")
        
        return final_decisions

    def _apply_decisions(self, decisions: List[Dict]):
        """Apply the given scheduling decisions."""
        for decision in decisions:
            logger.info(f"Applying decision: {decision}")
            try:
                action = decision.get('action')
                deployment_name = decision['pod_id'].replace('deployment/', '')
                replicas = decision.get('replicas')

                if action == 'scale_up':
                    self.deployment_manager.scale_deployment(self.namespace, deployment_name, replicas)
                elif action == 'scale_down':
                    self.deployment_manager.scale_deployment(self.namespace, deployment_name, replicas)
                elif action == 'upgrade_model':
                    # This is a simplified logic. A more sophisticated implementation would be needed for a real-world scenario.
                    pass
                elif action == 'migrate':
                    # This is a simplified logic. A more sophisticated implementation would be needed for a real-world scenario.
                    pass
            except Exception as e:
                logger.error(f"Error applying decision {decision}: {str(e)}")

    def _log_decisions(self, decisions: List[Dict], iteration: int):
        """Logs a list of scheduling decisions to the CSV file."""
        try:
            with open(self.decision_log_filepath, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.csv_headers)
                for idx, decision in enumerate(decisions):
                    involved_node_id = decision.get('source_node') or decision.get('target_node')
                    involved_node_data = self.cluster_state['nodes'].get(involved_node_id, {})
                    predictions = involved_node_data.get('predictions', [])

                    log_entry = {
                        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'iteration': iteration,
                        'decision_idx': idx,
                        'pod_id': decision.get('pod_id'),
                        'action': decision.get('action'),
                        'urgency': decision.get('urgency'),
                        'reason': decision.get('reason'),
                        'source_node': decision.get('source_node'),
                        'target_node': decision.get('target_node'),
                        'current_model': decision.get('current_model'),
                        'target_model': decision.get('target_model'),
                        'scheduler_type': decision.get('scheduler_type'),
                        'involved_node_id': involved_node_id,
                        'involved_node_current_cpu': involved_node_data.get('cpu_usage'),
                        'involved_node_current_memory': involved_node_data.get('memory_usage'),
                        'involved_node_predicted_cpu_max': max(predictions) if predictions else None,
                        'involved_node_predicted_cpu_avg': np.mean(predictions) if predictions else None
                    }
                    writer.writerow(log_entry)
            logger.info(f"Successfully logged {len(decisions)} decisions to {self.decision_log_filepath}")
        except Exception as e:
            logger.error(f"Error logging decisions: {str(e)}")

    def check_and_fix_node_constraint_violations(self):
        """Check for pods violating node constraints and trigger corrective actions"""
        try:
            violations = []
            
            for pod_id, pod_data in self.cluster_state['pods'].items():
                node_name = pod_data['node']
                
                # Extract model name from pod
                pod_name = pod_id.split('/')[-1]
                model_name = None
                for model in self.MODEL_HIERARCHY:
                    if pod_name.startswith(f"{model}-deployment"):
                        model_name = model
                        break
                
                if model_name:
                    # Check if this model is allowed on this node
                    node_constraints = self.node_constraints.get(node_name, {})
                    allowed_models = node_constraints.get('allowed_models', [])
                    
                    if allowed_models and model_name not in allowed_models:
                        violations.append({
                            'pod_id': pod_id,
                            'model': model_name,
                            'current_node': node_name,
                            'allowed_models': allowed_models
                        })
                        logger.warning(f"Node constraint violation: {model_name} pod on {node_name} (allowed: {allowed_models})")
            
            if violations:
                logger.info(f"Found {len(violations)} node constraint violations")
                # For now, we'll trigger a restart of affected deployments to let the new node affinity take effect
                self._trigger_deployment_restart_for_violations(violations)
            
            return violations
            
        except Exception as e:
            logger.error(f"Error checking node constraint violations: {str(e)}")
            return []

    def _trigger_deployment_restart_for_violations(self, violations: List[Dict]):
        """Trigger deployment restart to apply new node affinity rules"""
        try:
            affected_deployments = set()
            for violation in violations:
                pod_name = violation['pod_id'].split('/')[-1]
                if pod_name.startswith(violation['model'] + '-deployment'):
                    deployment_name = f"{violation['model']}-deployment"
                    affected_deployments.add(deployment_name)
            
            for deployment_name in affected_deployments:
                logger.info(f"Triggering restart for deployment {deployment_name} to apply node constraints")
                # Trigger a rolling restart by updating a label
                patch_body = {
                    "spec": {
                        "template": {
                            "metadata": {
                                "labels": {
                                    "restartedAt": str(datetime.now().timestamp())
                                }
                            }
                        }
                    }
                }
                
                self.deployment_manager.apps_v1.patch_namespaced_deployment(
                    name=deployment_name,
                    namespace=self.namespace,
                    body=patch_body
                )
                
        except Exception as e:
            logger.error(f"Error triggering deployment restart: {str(e)}")

    def suggest_optimal_pod_placement(self) -> Dict[str, List[str]]:
        """
        Suggest optimal pod placement across nodes based on constraints and load balancing
        Returns a dictionary with node_id as key and list of suggested models as value
        """
        return {}

    def _update_cluster_state(self):
        """Update internal cluster state representation using real Kubernetes API or simulation"""
        try:
            if self.k8s_client and self.resource_monitor:
                # Get real cluster data
                self._update_real_cluster_state()
            else:
                # Use simulation data with enhanced realism
                self._update_simulated_cluster_state()
                
        except Exception as e:
            logger.error(f"Error updating cluster state: {str(e)}")
            raise
    
    def _update_real_cluster_state(self):
        """Update cluster state using real Kubernetes API"""
        try:
            # Get all nodes and their resources
            nodes_resources = self.resource_monitor.get_all_nodes_resources()
            nodes_metrics = self.resource_monitor.get_all_nodes_metrics()

            self.cluster_state['nodes'].clear()

            # Update nodes information using real node names as keys
            for node_name, resources in nodes_resources.items():
                cpu_capacity_cores = self._parse_cpu_capacity(resources['cpu'])
                memory_capacity_bytes = self._parse_memory_capacity_to_bytes(resources['memory'])

                node_metrics = next((m for m in nodes_metrics if m['metadata']['name'] == node_name), None)

                if node_metrics:
                    cpu_used_cores = self._parse_cpu_usage_to_cores(node_metrics['usage']['cpu'])
                    mem_used_bytes = self._parse_memory_usage_to_bytes(node_metrics['usage']['memory'])

                    cpu_usage_percent = (cpu_used_cores / cpu_capacity_cores) * 100 if cpu_capacity_cores > 0 else 0.0
                    memory_usage_percent = (mem_used_bytes / memory_capacity_bytes) * 100 if memory_capacity_bytes > 0 else 0.0
                else:
                    cpu_used_cores = 0.0
                    mem_used_bytes = 0.0
                    cpu_usage_percent = 0.0
                    memory_usage_percent = 0.0

                self.cluster_state['nodes'][node_name] = {
                    'name': node_name,
                    'cpu_usage': cpu_usage_percent,
                    'memory_usage': memory_usage_percent,
                    'cpu_used_cores': cpu_used_cores,
                    'memory_used_bytes': mem_used_bytes,
                    'predictions': [],
                    'total_cpu': cpu_capacity_cores,
                    'total_memory': memory_capacity_bytes,
                    'original_cpu': cpu_capacity_cores
                }

            # Refresh node roles (agent vs master) for placement policy
            self._refresh_node_roles()

            # Populate current pods from cluster to support decisions
            self._update_real_pods()

            logger.info(
                f"Updated real cluster state for {len(self.cluster_state['nodes'])} nodes and "
                f"{len(self.cluster_state['pods'])} pods"
            )
            
        except Exception as e:
            logger.error(f"Error updating real cluster state: {str(e)}")
            raise
    
    def _update_simulated_cluster_state(self):
        """Update cluster state with enhanced simulation data"""
        try:
            # Create nodes based on the configurations in configs.json
            import random
            
            base_time = datetime.now()
            
            for node_config in self.nodes_config:
                node_id = str(node_config['cpu'])
                
                # Add some realistic variation based on time and load patterns
                time_factor = np.sin(base_time.hour * np.pi / 12) * 10  # Daily pattern
                noise = random.gauss(0, 5)  # Random variation
                
                cpu_usage = max(10, min(95, 30 + time_factor + noise))
                memory_usage = max(15, min(90, 40 + time_factor/2 + noise/2))
                
                self.cluster_state['nodes'][node_id] = {
                    'name': node_config['name'],
                    'cpu_usage': cpu_usage,
                    'memory_usage': memory_usage,
                    'predictions': [],
                    'total_cpu': node_config['cpu'],
                    'total_memory': node_config['memory'],
                    'original_cpu': node_config['cpu']
                }
            
            # Simulate pods running on nodes
            self._update_simulated_pods()
            
            logger.info(f"Updated simulated cluster state for {len(self.cluster_state['nodes'])} nodes")
            
        except Exception as e:
            logger.error(f"Error updating simulated cluster state: {str(e)}")
            raise
    
    def _update_simulated_pods(self):
        """Update simulated pod information"""
        try:
            # Clear existing pods
            self.cluster_state['pods'] = {}
            
            # Create sample pods
            pod_configs = [
                {'id': 'ai-model-1', 'node': '2', 'model': 'light', 'cpu_base': 35, 'mem_base': 40},
                {'id': 'ai-model-2', 'node': '4', 'model': 'medium', 'cpu_base': 55, 'mem_base': 65},
                {'id': 'ai-model-3', 'node': '6', 'model': 'heavy', 'cpu_base': 70, 'mem_base': 75},
                {'id': 'ai-model-4', 'node': '2', 'model': 'light', 'cpu_base': 25, 'mem_base': 30}
            ]
            
            for pod_config in pod_configs:
                # Add some variation to pod resource usage
                import random
                cpu_usage = max(5, min(95, pod_config['cpu_base'] + random.gauss(0, 10)))
                memory_usage = max(10, min(90, pod_config['mem_base'] + random.gauss(0, 5)))
                
                self.cluster_state['pods'][pod_config['id']] = {
                    'node': pod_config['node'],
                    'model': pod_config['model'],
                    'cpu_usage': cpu_usage,
                    'memory_usage': memory_usage,
                    'created_at': datetime.now() - timedelta(minutes=random.randint(10, 300))
                }
                
        except Exception as e:
            logger.error(f"Error updating simulated pods: {str(e)}")
            raise

    def _update_real_pods(self):
        """Populate cluster_state['pods'] with real pods in configured namespace and their usage percentages."""
        try:
            self.cluster_state['pods'].clear()

            # Build node capacity maps for percentage calculations
            node_cpu_capacity = {n: d['total_cpu'] for n, d in self.cluster_state['nodes'].items()}
            node_mem_capacity = {n: d['total_memory'] for n, d in self.cluster_state['nodes'].items()}

            # List pods in the configured namespace only
            all_pods = self.k8s_client.v1.list_namespaced_pod(namespace=self.namespace, watch=False)

            for pod in all_pods.items:
                node_name = getattr(pod.spec, 'node_name', None)
                phase = getattr(pod.status, 'phase', None)
                if not node_name or phase != 'Running':
                    continue

                namespace = pod.metadata.namespace
                pod_name = pod.metadata.name
                pod_id = f"{namespace}/{pod_name}"

                # Attempt to read metrics from metrics-server
                cpu_used_cores = 0.0
                mem_used_bytes = 0.0
                try:
                    pod_metrics = self.resource_monitor.get_pod_resource_usage(namespace, pod_name)
                    for c in pod_metrics.get('containers', []):
                        cpu_used_cores += self._parse_cpu_usage_to_cores(c['usage']['cpu'])
                        mem_used_bytes += self._parse_memory_usage_to_bytes(c['usage']['memory'])
                except Exception:
                    # Metrics may be missing for short-lived pods; skip
                    pass

                total_cpu = node_cpu_capacity.get(node_name, 0.0)
                total_mem = node_mem_capacity.get(node_name, 0.0)
                cpu_pct = (cpu_used_cores / total_cpu) * 100 if total_cpu > 0 else 0.0
                mem_pct = (mem_used_bytes / total_mem) * 100 if total_mem > 0 else 0.0

                self.cluster_state['pods'][pod_id] = {
                    'node': node_name,
                    'model': 'unknown',
                    'cpu_usage': cpu_pct,
                    'memory_usage': mem_pct,
                    'created_at': getattr(pod.status, 'start_time', datetime.now())
                }

        except Exception as e:
            logger.error(f"Error updating real pods: {str(e)}")

    def _refresh_node_roles(self):
        """Build node roles mapping using labels: control-plane/master => master, else agent."""
        try:
            self.node_roles = {}
            all_nodes = self.k8s_client.v1.list_node().items
            for n in all_nodes:
                labels = n.metadata.labels or {}
                is_master = bool(
                    labels.get('node-role.kubernetes.io/control-plane') is not None or
                    labels.get('node-role.kubernetes.io/master') is not None
                )
                self.node_roles[n.metadata.name] = {'master': is_master}
        except Exception as e:
            logger.error(f"Error updating real pods: {str(e)}")

    def _print_cluster_state(self, cluster_state: Dict):
        """Print current cluster state with predictions in a readable format"""
        try:
            logger.info("\n📊 CLUSTER STATE & PREDICTIONS")
            logger.info("-" * 60)
            
            # Print node information with real names, capacities, and predictions
            for node_name, node_data in cluster_state['nodes'].items():
                cpu_pct = node_data['cpu_usage']
                mem_pct = node_data['memory_usage']
                predictions = node_data.get('predictions', [])
                
                status = "🔴" if cpu_pct > self.cpu_threshold else "🟡" if cpu_pct > 60 else "🟢"
                
                # Use the new resource formatting
                resource_str = self._format_resource_usage(node_data)
                
                logger.info(f"{status} {node_name}")
                logger.info(f"   Current: {resource_str}")
                
                # Print predictions if available
                if predictions and len(predictions) > 0:
                    max_pred = max(predictions)
                    avg_pred = sum(predictions) / len(predictions)
                    min_pred = min(predictions)
                    
                    pred_status = "🔴" if max_pred > self.cpu_threshold else "🟡" if max_pred > 60 else "🟢"
                    logger.info(f"   Predicted CPU: {pred_status} Max: {max_pred:.1f}%, Avg: {avg_pred:.1f}%, Min: {min_pred:.1f}%")
                else:
                    logger.info(f"   Predicted CPU: ⚪ No predictions available")
                
                logger.info()
            
            # Print pod information (namespace-scoped)
            if cluster_state['pods']:
                logger.info(f"🎯 RUNNING PODS (namespace: {self.namespace})")
                logger.info("-" * 40)
                for pod_id, pod_data in cluster_state['pods'].items():
                    node = pod_data['node']
                    model = pod_data['model']
                    
                    # Use the new pod resource formatting
                    pod_resource_str = self._format_pod_resource_usage(pod_data)
                    
                    logger.info(f"   {pod_id} → Node {node} | {model} | {pod_resource_str}")
                logger.info()
            
            # Print prediction summary
            self._print_prediction_summary(cluster_state)
                    
        except Exception as e:
            logger.error(f"Error printing cluster state: {str(e)}")

    def _print_prediction_summary(self, cluster_state: Dict):
        """Print a summary of predictions across all nodes"""
        try:
            logger.info("🔮 PREDICTION SUMMARY")
            logger.info("-" * 30)
            
            total_nodes = len(cluster_state['nodes'])
            nodes_with_predictions = 0
            high_risk_nodes = 0
            underutilized_nodes = 0
            
            for node_name, node_data in cluster_state['nodes'].items():
                predictions = node_data.get('predictions', [])
                if predictions and len(predictions) > 0:
                    nodes_with_predictions += 1
                    max_pred = max(predictions)
                    avg_pred = sum(predictions) / len(predictions)
                    
                    if max_pred > self.cpu_threshold:
                        high_risk_nodes += 1
                    elif avg_pred < 30:
                        underutilized_nodes += 1
            
            logger.info(f"   Nodes with predictions: {nodes_with_predictions}/{total_nodes}")
            if high_risk_nodes > 0:
                logger.info(f"   🔴 High risk nodes (predicted overload): {high_risk_nodes}")
            if underutilized_nodes > 0:
                logger.info(f"   🟢 Underutilized nodes (predicted): {underutilized_nodes}")
            if nodes_with_predictions > 0 and high_risk_nodes == 0 and underutilized_nodes == 0:
                logger.info(f"   ✅ All predictions within normal range")
            
            logger.info()
                    
        except Exception as e:
            logger.error(f"Error printing prediction summary: {str(e)}")

    def _parse_cpu_capacity(self, cpu_str: str) -> float:
        """Parse CPU capacity string (e.g., '2000m' or '2') to cores"""
        try:
            s = str(cpu_str)
            if s.endswith('m'):
                return float(s[:-1]) / 1000.0
            return float(s)
        except Exception:
            return 0.0
    
    def _parse_memory_capacity_to_bytes(self, memory_str: str) -> float:
        """Parse memory capacity (e.g., '8192Mi', '8Gi') to bytes"""
        try:
            s = str(memory_str)
            if s.endswith('Ki'):
                return float(s[:-2]) * 1024
            if s.endswith('Mi'):
                return float(s[:-2]) * 1024 * 1024
            if s.endswith('Gi'):
                return float(s[:-2]) * 1024 * 1024 * 1024
            if s.endswith('Ti'):
                return float(s[:-2]) * 1024 * 1024 * 1024 * 1024
            return float(s)
        except Exception:
            return 0.0

    def _parse_cpu_usage_to_cores(self, cpu_str: str) -> float:
        """Parse metrics-server CPU usage (e.g., '123456n', '250m') to cores"""
        try:
            s = str(cpu_str)
            if s.endswith('n'):
                return float(s[:-1]) / 1e9
            if s.endswith('u'):
                return float(s[:-1]) / 1e6
            if s.endswith('m'):
                return float(s[:-1]) / 1000.0
            return float(s)
        except Exception:
            return 0.0

    def _parse_memory_usage_to_bytes(self, memory_str: str) -> float:
        """Parse metrics-server memory usage (e.g., '123456Ki', '256Mi') to bytes"""
        try:
            return self._parse_memory_capacity_to_bytes(memory_str)
        except Exception:
            return 0.0
    def run(self):
        """Main loop for Orchestrator scheduler with enhanced monitoring and decision making"""
        logger.info("Starting Orchestrator run loop...")
        logger.info("🚀 Starting Orchestrator scheduler with TimesFM predictions")
        
        # Print initial configuration
        logger.info("\n" + "="*80)
        logger.info("🤖 Orchestrator - Generative AI-based Kubernetes Scheduler")
        logger.info("="*80)
        logger.info(f"Monitoring Interval: {self.monitoring_interval} seconds")
        logger.info(f"CPU Threshold: {self.cpu_threshold}%")
        logger.info(f"Memory Threshold: {self.memory_threshold}%")
        logger.info(f"Max Replicas per Model: {self.max_replicas_per_model}")
        logger.info(f"Model Hierarchy: {' → '.join(MODEL_HIERARCHY)} (upgrade priority: scale-up > upgrade)")
        logger.info(f"Core Mapping: {self.core_mapping}")
        logger.info(f"Namespace: {self.namespace}")
        logger.info(f"One Decision per Node per Iteration: ✅ (prevents node overwhelm)")
        
        # Print node constraints
        if self.node_constraints:
            logger.info("\nNode-specific Constraints:")
            for node_id, constraints in self.node_constraints.items():
                logger.info(f"  {node_id}:")
                if 'allowed_models' in constraints:
                    logger.info(f"    - Allowed models: {constraints['allowed_models']}")
                if 'max_m_models' in constraints:
                    logger.info(f"    - Max 'm' models: {constraints['max_m_models']}")
                if 'max_total_replicas' in constraints:
                    logger.info(f"    - Max total replicas: {constraints['max_total_replicas']}")
        
        # Print node constraint enforcement info
        if self.deployment_manager and hasattr(self.deployment_manager, 'model_to_nodes'):
            logger.info("\nNode Constraint Enforcement:")
            for model, allowed_nodes in self.deployment_manager.model_to_nodes.items():
                logger.info(f"  {model} → {allowed_nodes}")
            logger.info("🛡️  New deployments will enforce node constraints via affinity rules")
        
        # Print default placement configuration
        if self.default_placement:
            logger.info("\nDefault Placement Configuration:")
            for node_id, models in self.default_placement.items():
                logger.info(f"  {node_id}: {models}")
            logger.info("🎯 AI Scheduler will converge to default placement when load is low")
        
        if self.prefer_agent_nodes:
            logger.info(f"Agent-first placement enabled; master allowed only if agents > {self.use_master_threshold:.0f}% load")
        
        # Print scheduling mode
        if self.predictor:
            logger.info("🔮 AI-First Scheduling: AI (proactive, max 2) → Regular (reactive, max 3) ✅")
            logger.info("🤖 TimesFM-based predictions enabled ✅")
            logger.info("⚠️  AI Scheduler: Predictions-only, NO model upgrades (migrations & scaling only)")
            logger.info("📊 Regular Scheduler: Full capabilities (only runs if AI makes no decisions)")
        else:
            logger.info("📊 Regular Scheduling only (AI predictions disabled) ⚠️")
        
        if self.k8s_client:
            logger.info("Real Kubernetes cluster detected ✅")
        else:
            logger.info("Running in simulation mode ⚠️")
        logger.info("="*80)
        
        iteration = 0
        
        while True:
            try:
                iteration += 1
                logger.info(f"\n🔄 Monitoring Cycle #{iteration} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                
                # Monitor cluster (real metrics only)
                cluster_state = self.monitor_cluster()
                
                # Print current cluster state
                self._print_cluster_state(cluster_state)
                
                # Print intelligent placement suggestions
                self.print_placement_suggestions()
                
                # Make and apply scheduling decisions (hybrid approach)
                decisions = self.make_scheduling_decisions()

                if decisions:
                    self._log_decisions(decisions, iteration)
                    self._apply_decisions(decisions)
                    # Count decisions by type
                    ai_decisions = [d for d in decisions if d.get('scheduler_type') == 'ai']
                    regular_decisions = [d for d in decisions if d.get('scheduler_type') == 'regular']
                    logger.info(f"\n📊 Applied {len(decisions)} scheduling decisions:")
                    if regular_decisions:
                        logger.info(f"   • {len(regular_decisions)} reactive (regular scheduler)")
                    if ai_decisions:
                        logger.info(f"   • {len(ai_decisions)} proactive (AI scheduler)")
                else:
                    logger.info("\n✅ No actions needed - cluster operating optimally")
                
                # Check for node constraint violations and fix them
                if self.deployment_manager and iteration % 3 == 0:  # Check every 3 iterations
                    violations = self.check_and_fix_node_constraint_violations()
                    if violations:
                        logger.info(f"🔧 Fixed {len(violations)} node constraint violations")
                
                # Print next check time
                next_check = datetime.now() + timedelta(seconds=self.monitoring_interval)
                logger.info(f"⏰ Next check: {next_check.strftime('%H:%M:%S')}")
                logger.info("="*80)
                
                # Sleep until next monitoring interval
                time.sleep(self.monitoring_interval)
                
            except KeyboardInterrupt:
                logger.info("Orchestrator scheduler stopped by user")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {str(e)}")
                logger.info(f"❌ Error occurred: {str(e)}")
                logger.info(f"⏳ Retrying in {self.monitoring_interval} seconds...")
                time.sleep(self.monitoring_interval)


    def _format_resource_usage(self, node_data: Dict) -> str:
        """Format resource usage with both units and percentages"""
        try:
            cpu_usage_pct = node_data.get('cpu_usage', 0.0)
            memory_usage_pct = node_data.get('memory_usage', 0.0)
            
            # Get actual resource values
            cpu_used_cores = node_data.get('cpu_used_cores', 0.0)
            memory_used_bytes = node_data.get('memory_used_bytes', 0.0)
            total_cpu = node_data.get('total_cpu', 0.0)
            total_memory = node_data.get('total_memory', 0.0)
            
            # Format CPU
            if cpu_used_cores > 0 and total_cpu > 0:
                cpu_str = f"{cpu_used_cores:.2f}/{total_cpu:.1f} cores ({cpu_usage_pct:.1f}%)"
            else:
                cpu_str = f"{cpu_usage_pct:.1f}%"
            
            # Format Memory
            if memory_used_bytes > 0 and total_memory > 0:
                memory_used_mb = memory_used_bytes / (1024 * 1024)  # Convert bytes to MB
                total_memory_mb = total_memory / (1024 * 1024) if total_memory > 1024 * 1024 else total_memory
                
                if total_memory_mb >= 1024:
                    memory_used_gb = memory_used_mb / 1024
                    total_memory_gb = total_memory_mb / 1024
                    memory_str = f"{memory_used_gb:.1f}/{total_memory_gb:.1f} GB ({memory_usage_pct:.1f}%)"
                else:
                    memory_str = f"{memory_used_mb:.0f}/{total_memory_mb:.0f} MB ({memory_usage_pct:.1f}%)"
            else:
                memory_str = f"{memory_usage_pct:.1f}%"
            
            return f"CPU: {cpu_str}, Memory: {memory_str}"
            
        except Exception as e:
            logger.error(f"Error formatting resource usage: {str(e)}")
            return f"CPU: {cpu_usage_pct:.1f}%, Memory: {memory_usage_pct:.1f}%"

    def _format_pod_resource_usage(self, pod_data: Dict) -> str:
        """Format pod resource usage with units"""
        try:
            cpu_usage_pct = pod_data.get('cpu_usage', 0.0)
            memory_usage_pct = pod_data.get('memory_usage', 0.0)
            
            # For pods, we might not have absolute values, so just show percentages
            return f"CPU: {cpu_usage_pct:.1f}%, Memory: {memory_usage_pct:.1f}%"
            
        except Exception as e:
            logger.error(f"Error formatting pod resource usage: {str(e)}")
            return f"CPU: {cpu_usage_pct:.1f}%, Memory: {memory_usage_pct:.1f}%"

    def print_placement_suggestions(self):
        """Print intelligent pod placement suggestions"""
        try:
            suggestions = self.suggest_optimal_pod_placement()
            if suggestions:
                logger.info("\n💡 INTELLIGENT POD PLACEMENT SUGGESTIONS")
                logger.info("-" * 50)
                for node_name, node_suggestions in suggestions.items():
                    node_data = self.cluster_state['nodes'].get(node_name, {})
                    cpu_usage = node_data.get('cpu_usage', 0)
                    total_cpu = node_data.get('total_cpu', 0)
                    
                    logger.info(f"\n{node_name} ({total_cpu} cores, {cpu_usage:.1f}% used):")
                    for suggestion in node_suggestions:
                        logger.info(f"  • {suggestion}")
                logger.info("-" * 50)
        except Exception as e:
            logger.error(f"Error printing placement suggestions: {str(e)}")


if __name__ == "__main__":
    try:
        logger.info("Initializing Orchestrator...")
        with open('configs.json', 'r') as f:
            config = json.load(f)
        orchestrator = Orchestrator(
            dataset_path=config.get('DATASET_PATH'),
            monitoring_interval=config.get('MONITORING_INTERVAL', 30),
            namespace=config.get('NAMESPACE', 'prokube'),
            prefer_agent_nodes=config.get('PREFER_AGENT_NODES', True),
            use_master_threshold=config.get('USE_MASTER_THRESHOLD', 80),
            max_replicas_per_model=config.get('MAX_REPLICAS_PER_MODEL', 3),
        )
        
        logger.info("✅ Orchestrator initialized successfully!")
        logger.info("TimesFM predictions ready!")
        logger.info("Starting monitoring loop...")
        time.sleep(3)
        
        orchestrator.run()
        
    except KeyboardInterrupt:
        logger.info("\nOrchestrator stopped by user")
    except Exception as e:
        logger.error(f"Startup error: {str(e)}")
        exit(1)
