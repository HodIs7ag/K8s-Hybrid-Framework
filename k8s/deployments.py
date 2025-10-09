from kubernetes import client
from kubernetes.client.rest import ApiException
import logging
from typing import Dict, List, Optional
import json

class DeploymentManager:
    def __init__(self, k8s_client):
        self.apps_v1 = k8s_client.apps_v1
        self.node_constraints = {}
        self._load_node_constraints()
    
    def _load_node_constraints(self):
        """Load node constraints from configs.json"""
        try:
            with open('configs.json', 'r') as f:
                config = json.load(f)
            
            # Build a mapping of model -> allowed_nodes
            self.model_to_nodes = {}
            for node_name, node_config in config.get('nodes', {}).items():
                allowed_models = node_config.get('constraints', {}).get('allowed_models', [])
                for model in allowed_models:
                    if model not in self.model_to_nodes:
                        self.model_to_nodes[model] = []
                    self.model_to_nodes[model].append(node_name)
            
            logging.info(f"Loaded node constraints")
        except Exception as e:
            logging.warning(f"Failed to load node constraints: {str(e)}")
            self.model_to_nodes = {}
    
    def _get_allowed_nodes_for_model(self, model_name: str) -> List[str]:
        """Get list of nodes that are allowed to run a specific model"""
        return self.model_to_nodes.get(model_name, [])

    def create_deployment(self, namespace: str, name: str, container_image: str,
                         replicas: int = 1, requests: Dict = None, limits: Dict = None,
                         labels: Dict = None, env_vars: Optional[Dict[str, str]] = None,
                         model_name: str = None) -> client.V1Deployment:
        """
        Create a new deployment
        Args:
            namespace: Target namespace
            name: Deployment name
            container_image: Container image to use
            replicas: Number of replicas
            requests: Resource requests
            limits: Resource limits
            labels: Deployment labels
            env_vars: Environment variables for the container
            model_name: Model name for node constraint enforcement
        """
        try:
            if isinstance(env_vars, dict):
                env = [client.V1EnvVar(name=k, value=v) for k, v in env_vars.items()] if env_vars else []
            else:
                env = env_vars

            resources_obj = None
            if requests or limits:
                resources_obj = client.V1ResourceRequirements(
                    requests=requests,
                    limits=limits
                )

            container = client.V1Container(
                name=name,
                image=container_image,
                env=env,
                resources=resources_obj
            )

            # Create pod spec with node constraints if model_name is provided
            pod_spec = client.V1PodSpec(containers=[container])
            
            # Add node affinity based on model constraints
            if model_name:
                allowed_nodes = self._get_allowed_nodes_for_model(model_name)
                if allowed_nodes:
                    node_affinity = self._create_node_affinity(allowed_nodes)
                    pod_spec.affinity = client.V1Affinity(node_affinity=node_affinity)
                    logging.info(f"Applied node constraints for model {model_name}: {allowed_nodes}")

            template = client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels=labels or {"app": name}),
                spec=pod_spec
            )

            spec = client.V1DeploymentSpec(
                replicas=replicas,
                selector=client.V1LabelSelector(match_labels=labels or {"app": name}),
                template=template
            )

            deployment = client.V1Deployment(
                api_version="apps/v1",
                kind="Deployment",
                metadata=client.V1ObjectMeta(name=name),
                spec=spec
            )

            return self.apps_v1.create_namespaced_deployment(
                namespace=namespace,
                body=deployment
            )
        except ApiException as e:
            logging.error(f"Failed to create deployment {name}: {str(e)}")
            raise

    def _create_node_affinity(self, allowed_nodes: List[str]) -> client.V1NodeAffinity:
        """Create node affinity to restrict pods to specific nodes"""
        return client.V1NodeAffinity(
            required_during_scheduling_ignored_during_execution=client.V1NodeSelector(
                node_selector_terms=[
                    client.V1NodeSelectorTerm(
                        match_expressions=[
                            client.V1NodeSelectorRequirement(
                                key="kubernetes.io/hostname",
                                operator="In",
                                values=allowed_nodes
                            )
                        ]
                    )
                ]
            )
        )

    def apply_node_constraints_to_existing_deployments(self, namespace: str):
        """Apply node constraints to existing deployments based on their model names"""
        try:
            deployments = self.list_deployments(namespace)
            updated_count = 0
            
            for deployment in deployments:
                deployment_name = deployment.metadata.name
                
                # Extract model name from deployment name (e.g., "yolo11n-deployment" -> "yolo11n")
                if deployment_name.endswith('-deployment'):
                    model_name = deployment_name.replace('-deployment', '')
                    allowed_nodes = self._get_allowed_nodes_for_model(model_name)
                    
                    if allowed_nodes:
                        # Check if deployment already has node affinity
                        current_affinity = deployment.spec.template.spec.affinity
                        if not current_affinity or not current_affinity.node_affinity:
                            node_affinity = self._create_node_affinity(allowed_nodes)
                            
                            # Patch the deployment to add node affinity
                            patch_body = {
                                "spec": {
                                    "template": {
                                        "spec": {
                                            "affinity": {
                                                "nodeAffinity": node_affinity.to_dict()
                                            }
                                        }
                                    }
                                }
                            }
                            
                            self.apps_v1.patch_namespaced_deployment(
                                name=deployment_name,
                                namespace=namespace,
                                body=patch_body
                            )
                            
                            updated_count += 1
                            logging.info(f"Applied node constraints to {deployment_name} for model {model_name}: {allowed_nodes}")
            
            logging.info(f"Updated {updated_count} deployments with node constraints")
            return updated_count
            
        except ApiException as e:
            logging.error(f"Failed to apply node constraints to existing deployments: {str(e)}")
            raise

    def create_model_deployment(self, namespace: str, model_name: str, model_config: Dict, replicas: int = 1):
        """Create a deployment for a specific model with proper node constraints"""
        deployment_name = f"{model_name}-deployment"
        
        # Extract resource requirements from model config
        requests = {
            "cpu": model_config.get("cpu", "0.5"),
            "memory": model_config.get("memory", "1024Mi")
        }
        limits = requests.copy()  # Use same values for limits
        
        return self.create_deployment(
            namespace=namespace,
            name=deployment_name,
            container_image=model_config.get("image"),
            replicas=replicas,
            requests=requests,
            limits=limits,
            labels={"app": deployment_name, "model": model_name},
            model_name=model_name
        )

    def delete_deployment(self, namespace: str, name: str):
        """Delete a deployment"""
        try:
            return self.apps_v1.delete_namespaced_deployment(
                name=name,
                namespace=namespace
            )
        except ApiException as e:
            logging.error(f"Failed to delete deployment {name}: {str(e)}")
            raise

    def get_deployment(self, namespace: str, name: str) -> client.V1Deployment:
        """Get deployment details"""
        try:
            return self.apps_v1.read_namespaced_deployment(
                name=name,
                namespace=namespace
            )
        except ApiException as e:
            logging.error(f"Failed to get deployment {name}: {str(e)}")
            raise

    def list_deployments(self, namespace: str = "default", label_selector: str = None) -> List[client.V1Deployment]:
        """List deployments in namespace"""
        try:
            return self.apps_v1.list_namespaced_deployment(
                namespace=namespace,
                label_selector=label_selector
            ).items
        except ApiException as e:
            logging.error(f"Failed to list deployments in namespace {namespace}: {str(e)}")
            raise

    def scale_deployment(self, namespace: str, name: str, replicas: int):
        """Scale deployment to specified number of replicas"""
        try:
            return self.apps_v1.patch_namespaced_deployment_scale(
                name=name,
                namespace=namespace,
                body={"spec": {"replicas": replicas}}
            )
        except ApiException as e:
            logging.error(f"Failed to scale deployment {name}: {str(e)}")
            raise

    def update_deployment_image(self, namespace: str, name: str, container_name: str, new_image: str):
        """Update deployment container image"""
        try:
            return self.apps_v1.patch_namespaced_deployment(
                name=name,
                namespace=namespace,
                body={
                    "spec": {
                        "template": {
                            "spec": {
                                "containers": [{
                                    "name": container_name,
                                    "image": new_image
                                }]
                            }
                        }
                    }
                }
            )
        except ApiException as e:
            logging.error(f"Failed to update deployment {name} image: {str(e)}")
            raise

    def list_deployments(self, namespace: str) -> List[client.V1Deployment]:
        """List all deployments in a namespace"""
        try:
            return self.apps_v1.list_namespaced_deployment(namespace).items
        except ApiException as e:
            logging.error(f"Failed to list deployments in namespace {namespace}: {str(e)}")
            raise
