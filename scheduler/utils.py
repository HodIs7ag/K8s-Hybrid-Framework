from typing import Dict, List

def get_current_models_on_node(node_id: str, cluster_state: Dict, model_hierarchy: List[str]) -> List[str]:
    """Get a list of models currently running on a specific node."""
    models = []
    for pod_id, pod_data in cluster_state['pods'].items():
        if pod_data.get('node') == node_id:
            try:
                # Extract model name from pod_id like 'prokube/yolo11s-deployment-84b86f8584-26k7t'
                # Split by '/' to get the pod name part, then extract model from deployment name
                pod_name = pod_id.split('/')[-1]  # Get 'yolo11s-deployment-84b86f8584-26k7t'
                
                # Find model name by checking which model hierarchy item is in the pod name
                for model in model_hierarchy:
                    if pod_name.startswith(f"{model}-deployment"):
                        models.append(model)
                        break
            except (IndexError, AttributeError):
                continue
    return models

def count_replicas_on_node(node_id: str, cluster_state: Dict) -> int:
    """Count total number of replicas currently on a specific node"""
    count = 0
    for pod_id, pod_data in cluster_state['pods'].items():
        if pod_data.get('node') == node_id:
            count += 1
    return count

def count_model_replicas_on_node(node_id: str, model: str, cluster_state: Dict) -> int:
    """Count number of specific model replicas currently on a specific node"""
    count = 0
    for pod_id, pod_data in cluster_state['pods'].items():
        if pod_data.get('node') == node_id:
            pod_name = pod_id.split('/')[-1]  # Get pod name from full pod_id
            if pod_name.startswith(f"{model}-deployment"):
                count += 1
    return count

def get_default_placement_preferred_upgrades(node_id: str, current_models: List[str], desired_models: List[str], allowed_models: List[str]) -> List[tuple]:
    """Get preferred model upgrades to align with default placement."""
    # This is a simplified logic. A more sophisticated implementation would be needed for a real-world scenario.
    return []

def can_node_accommodate_upgrade(node_id: str, node_data: Dict, lighter_model: str, heavier_model: str) -> bool:
    """Check if a node can accommodate a model upgrade."""
    # This is a simplified logic. A more sophisticated implementation would be needed for a real-world scenario.
    return True

def find_deployment_by_model(model: str) -> str:
    """Find a deployment by model name."""
    return f"{model}-deployment"

def can_node_accommodate_model(node_id: str, node_data: Dict, model: str) -> bool:
    """Check if a node can accommodate a new model."""
    # This is a simplified logic. A more sophisticated implementation would be needed for a real-world scenario.
    return True

def iterate_nodes_preferred_order(cluster_state: Dict, node_roles: Dict) -> List[tuple]:
    """Iterate through nodes in a preferred order (agents first)."""
    nodes = list(cluster_state['nodes'].items())
    nodes.sort(key=lambda item: node_roles.get(item[0], {}).get('master', False))
    return nodes
