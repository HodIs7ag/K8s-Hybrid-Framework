import logging
import time
import requests
import subprocess
import json
from typing import Dict, List, Optional
from kubernetes.client.rest import ApiException
from k8s import (
    K8sClient,
    PodManager,
    DeploymentManager,
    ServiceManager,
    NamespaceManager,
    ResourceMonitor
)
import sys

logging.basicConfig(
            stream=sys.stdout, level=logging.INFO, format='%(levelname)s - %(message)s')

class ClusterTest:
    def __init__(self, namespace: str = "test-namespace"):
        self.namespace = namespace
        self.k8s_client = K8sClient()
        self.pod_manager = PodManager(self.k8s_client)
        self.deployment_manager = DeploymentManager(self.k8s_client)
        self.service_manager = ServiceManager(self.k8s_client)
        self.namespace_manager = NamespaceManager(self.k8s_client)
        self.resource_monitor = ResourceMonitor(self.k8s_client)
        
        # Load model configurations from configs.json
        with open('configs.json', 'r') as f:
            self.config = json.load(f)
        self.models = self.config.get('models', [])
        
        # Configure logging stream handler
        self.logger = logging.getLogger(__name__)

    def _check_minikube_status(self) -> bool:
        """Check if minikube is running"""
        try:
            result = subprocess.run(['minikube', 'status'], capture_output=True, text=True)
            return "Running" in result.stdout
        except Exception as e:
            self.logger.error(f"Failed to check minikube status: {str(e)}")
            return False

    def _check_metrics_server(self) -> bool:
        """Check if metrics-server is running"""
        try:
            # First check if metrics-server deployment exists
            result = subprocess.run(['kubectl', 'get', 'deployment', 'metrics-server', '-n', 'kube-system'], 
                                  capture_output=True, text=True)
            if "metrics-server" not in result.stdout:
                self.logger.error("Metrics-server deployment not found. Please enable it with: minikube addons enable metrics-server")
                return False
            
            # Then check if metrics-server is ready
            result = subprocess.run(['kubectl', 'get', 'deployment', 'metrics-server', '-n', 'kube-system', '-o', 'jsonpath="{.status.readyReplicas}"'], 
                                  capture_output=True, text=True)
            if result.stdout.strip('"') != "1":
                self.logger.error("Metrics-server is not ready. Please wait for it to be ready or restart minikube")
                return False
                
            return True
        except Exception as e:
            self.logger.error(f"Failed to check metrics-server: {str(e)}")
            return False

    def _ensure_clean_environment(self) -> bool:
        """Ensure clean test environment by removing any existing test namespace"""
        try:
            # Check if namespace exists
            try:
                self.namespace_manager.get_namespace(self.namespace)
                self.logger.info(f"Found existing namespace {self.namespace}, cleaning up...")
                
                # Delete all resources in the namespace
                self._delete_namespace_resources()
                
                # Delete the namespace
                self.namespace_manager.delete_namespace(self.namespace)
                
                # Wait for namespace to be fully deleted
                self._wait_for_namespace_deletion()
                
                self.logger.info(f"Successfully cleaned up namespace {self.namespace}")
            except ApiException as e:
                if e.status == 404:
                    self.logger.info(f"Namespace {self.namespace} does not exist, proceeding with clean environment")
                else:
                    raise
            
            return True
        except Exception as e:
            self.logger.error(f"Failed to ensure clean environment: {str(e)}")
            return False

    def _delete_namespace_resources(self):
        """Delete all resources in the namespace"""
        try:
            # Delete all deployments
            deployments = self.deployment_manager.list_deployments(self.namespace)
            for deployment in deployments:
                try:
                    self.deployment_manager.delete_deployment(self.namespace, deployment.metadata.name)
                except ApiException as e:
                    if e.status != 404:
                        raise

            # Delete all services
            services = self.service_manager.list_services(self.namespace)
            for service in services:
                try:
                    self.service_manager.delete_service(self.namespace, service.metadata.name)
                except ApiException as e:
                    if e.status != 404:
                        raise

            # Wait for resources to be deleted
            time.sleep(10)
        except Exception as e:
            self.logger.error(f"Failed to delete namespace resources: {str(e)}")
            raise

    def _wait_for_namespace_deletion(self, timeout: int = 60):
        """Wait for namespace to be fully deleted"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                self.namespace_manager.get_namespace(self.namespace)
                time.sleep(2)
            except ApiException as e:
                if e.status == 404:
                    return True
                raise
        raise TimeoutError(f"Namespace {self.namespace} failed to delete within {timeout} seconds")

    def setup_test_environment(self):
        """Create test namespace and verify cluster access"""
        try:
            # Check metrics-server status, which is required for monitoring
            if self.k8s_client.current_context == 'minikube':
                if not self._check_metrics_server():
                    self.logger.error("Metrics-server is not running or not ready. Please ensure it is enabled and running in your cluster.")
                    return False
            else:
                self.logger.info(f"Skipping metrics-server check for non-minikube context ('{self.k8s_client.current_context}')")


            # Ensure clean environment
            if not self._ensure_clean_environment():
                return False

            # Create test namespace
            try:
                self.namespace_manager.create_namespace(
                    name=self.namespace,
                    labels={"purpose": "testing"}
                )
                self.logger.info(f"Created test namespace: {self.namespace}")
                
                # Wait for namespace to be ready
                time.sleep(5)
            except ApiException as e:
                if e.status == 409:  # Conflict - namespace already exists
                    self.logger.error(f"Namespace {self.namespace} still exists after cleanup")
                    return False
                else:
                    raise
            
            # Verify cluster access
            cluster_info = self.k8s_client.get_cluster_info()
            self.logger.info("Successfully connected to cluster")
            return True
        except Exception as e:
            self.logger.error(f"Failed to setup test environment: {str(e)}")
            return False

    def create_model_deployment(self, model: Dict) -> bool:
        """Create a deployment for a specific AI model"""
        try:
            deployment_name = f"{model['name']}-deployment"
            
            # Define environment variables, including the node name from the Downward API
            from kubernetes import client
            env_vars = [
                client.V1EnvVar(name='MODEL_TYPE', value=model['name']),
                client.V1EnvVar(
                    name='NODE_NAME',
                    value_from=client.V1EnvVarSource(
                        field_ref=client.V1ObjectFieldSelector(
                            field_path='spec.nodeName'
                        )
                    )
                )
            ]

            self.deployment_manager.create_deployment(
                namespace=self.namespace,
                name=deployment_name,
                container_image=model['image'],
                replicas=1,
                # requests={"cpu": model['cpu'], "memory": model['memory']},
                # limits={"cpu": model['cpu'], "memory": model['memory']},
                labels={"app": model['name']},
                env_vars=env_vars
            )
            self.logger.info(f"Created deployment {deployment_name}")
            
            # Wait for deployment to be ready
            self._wait_for_deployment_ready(deployment_name, 1)
            return True
        except Exception as e:
            self.logger.error(f"Failed to create deployment for model {model['name']}: {str(e)}")
            return False

    def _wait_for_deployment_ready(self, name: str, expected_replicas: int, timeout: int = 300):
        """Wait for deployment to be ready"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                deployment = self.deployment_manager.get_deployment(self.namespace, name)
                if (deployment.status.ready_replicas == expected_replicas and 
                    deployment.status.available_replicas == expected_replicas):
                    self.logger.info(f"Deployment {name} is ready")
                    return True
                time.sleep(5)
            except Exception as e:
                self.logger.error(f"Error checking deployment status: {str(e)}")
                time.sleep(5)
        raise TimeoutError(f"Deployment {name} failed to become ready within timeout")

    def create_model_service(self, model: Dict) -> Optional[str]:
        """Create a service for a specific AI model"""
        try:
            service_name = f"{model['name']}-service"
            service = self.service_manager.create_service(
                namespace=self.namespace,
                name=service_name,
                selector={"app": model['name']},
                ports=[{"port": 80, "target_port": 5000}], # Assuming models listen on 5000
                service_type="NodePort"
            )
            
            node_port = service.spec.ports[0].node_port
            host_ip = self._get_node_ip()
            if not host_ip:
                self.logger.error(f"Could not determine host IP for the service {service_name}.")
                return None
                
            service_url = f"http://{host_ip}:{node_port}"
            self.logger.info(f"Created service {service_name} accessible at: {service_url}")
            return service_url
        except Exception as e:
            self.logger.error(f"Failed to create service for model {model['name']}: {str(e)}")
            return None

    def _get_node_ip(self) -> str:
        """Get node IP address"""
        try:
            if self.k8s_client.current_context == 'minikube':
                result = subprocess.run(['minikube', 'ip'], capture_output=True, text=True)
                ip = result.stdout.strip()
                if not ip:
                    raise ValueError("Failed to get minikube IP")
                return ip
            
            if self.k8s_client.host:
                return self.k8s_client.host
            
            # Fallback to get the first node's IP if host not specified
            nodes = self.k8s_client.v1.list_node().items
            if nodes:
                for address in nodes[0].status.addresses:
                    if address.type == "InternalIP":
                        return address.address

            raise ValueError("Could not determine node IP")
        except Exception as e:
            self.logger.error(f"Failed to get node IP: {str(e)}")
            return None

    def test_service_accessibility(self, service_url: str, num_requests: int = 10) -> bool:
        """Test service accessibility and load balancing"""
        try:
            success_count = 0
            for i in range(num_requests):
                try:
                    response = requests.get(service_url, timeout=10)
                    if response.status_code == 200:
                        success_count += 1
                        self.logger.info(f"Request {i+1}/{num_requests} successful")
                    else:
                        self.logger.error(f"Request {i+1} failed with status code: {response.status_code}")
                    time.sleep(0.5)  # Small delay between requests
                except requests.RequestException as e:
                    self.logger.error(f"Request {i+1} failed: {str(e)}")
            
            success_rate = (success_count / num_requests) * 100
            self.logger.info(f"Service accessibility test completed. Success rate: {success_rate}%")
            return success_rate >= 90  # Consider test passed if 90% or more requests succeed
        except Exception as e:
            self.logger.error(f"Service accessibility test failed: {str(e)}")
            return False

    def monitor_test_resources(self, duration: int = 300) -> Dict:
        """Monitor resource usage during test"""
        try:
            start_time = time.time()
            end_time = start_time + duration
            resource_usage = []
            
            while time.time() < end_time:
                try:
                    # Get namespace resource usage
                    usage = self.resource_monitor.get_namespace_resource_usage(self.namespace)
                    resource_usage.append(usage)
                    
                    # Get pod metrics
                    pods = self.pod_manager.list_pods(self.namespace)
                    for pod in pods:
                        try:
                            pod_metrics = self.pod_manager.get_pod_metrics(self.namespace, pod.metadata.name)
                            self.logger.info(f"Pod {pod.metadata.name} metrics: {pod_metrics}")
                        except Exception as e:
                            self.logger.warning(f"Could not get metrics for pod {pod.metadata.name}: {str(e)}")
                    
                    time.sleep(30)  # Collect metrics every 30 seconds
                except Exception as e:
                    self.logger.error(f"Error collecting metrics: {str(e)}")
                    time.sleep(5)  # Wait a bit before retrying
            
            return {
                "resource_usage": resource_usage,
                "duration": duration
            }
        except Exception as e:
            self.logger.error(f"Resource monitoring failed: {str(e)}")
            return {}

    def cleanup(self):
        """Clean up test resources"""
        try:
            # Delete all deployments
            deployments = self.deployment_manager.list_deployments(self.namespace)
            for deployment in deployments:
                try:
                    self.deployment_manager.delete_deployment(self.namespace, deployment.metadata.name)
                except ApiException as e:
                    if e.status != 404:
                        raise
            
            # Delete all services
            services = self.service_manager.list_services(self.namespace)
            for service in services:
                try:
                    self.service_manager.delete_service(self.namespace, service.metadata.name)
                except ApiException as e:
                    if e.status != 404:
                        raise

            # Delete namespace
            try:
                self.namespace_manager.delete_namespace(self.namespace)
            except ApiException as e:
                if e.status != 404:  # Ignore if namespace doesn't exist
                    raise
            
            self.logger.info("Successfully cleaned up test resources")
        except Exception as e:
            self.logger.error(f"Cleanup failed: {str(e)}")

    def run_full_test(self):
        """Run complete cluster test"""
        try:
            # Setup
            if not self.setup_test_environment():
                return False
            
            # Create deployment
            if not self.create_test_deployment():
                return False
            
            # Create service
            service_url = self.create_test_service()
            if not service_url:
                return False
            
            # Wait for service to be ready
            time.sleep(10)
            
            # Test service accessibility
            if not self.test_service_accessibility(service_url):
                return False
            
            # Monitor resources
            resource_metrics = self.monitor_test_resources()
            
            # Cleanup
            self.cleanup()
            
            self.logger.info("Cluster test completed successfully")
            return True
        except Exception as e:
            self.logger.error(f"Cluster test failed: {str(e)}")
            try:
                self.cleanup()
            except Exception as cleanup_error:
                self.logger.error(f"Cleanup after test failure also failed: {str(cleanup_error)}")
            return False
        
    def initialize_cluster(self):
        self.logger.info("Initializing cluster...")
        try:
            # Setup
            if not self.setup_test_environment():
                return False
            
            # Create a deployment and service for each model
            for model in self.models:
                if not self.create_model_deployment(model):
                    return False
                
                service_url = self.create_model_service(model)
                if not service_url:
                    return False
            
            self.logger.info("Cluster initialized successfully with all models")
            return True
        except Exception as e:
            self.logger.error(f"Cluster initialization failed: {str(e)}")
            try:
                self.cleanup()
            except Exception as cleanup_error:
                self.logger.error(f"Cleanup after test failure also failed: {str(cleanup_error)}")
            return False
        

if __name__ == "__main__":
    if '--test' in sys.argv:
        # Run the full test suite in a temporary namespace
        test_cluster = ClusterTest(namespace="test")
        success = test_cluster.run_full_test()
        print(f"Test {'passed' if success else 'failed'}")
    else:
        # Initialize the cluster with the production namespace
        real_cluster = ClusterTest(namespace="prokube")
        success = real_cluster.initialize_cluster()
        print(f"Initialization {'succeeded' if success else 'failed'}")
