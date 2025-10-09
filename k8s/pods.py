from kubernetes import client
from kubernetes.client.rest import ApiException
import logging
from typing import Dict, List, Optional

class PodManager:
    def __init__(self, k8s_client):
        self.v1 = k8s_client.v1
        self.metrics_api = k8s_client.metrics_api

    def create_pod(self, namespace: str, pod_name: str, container_image: str, 
                  resources: Dict = None, labels: Dict = None) -> client.V1Pod:
        """
        Create a new pod
        Args:
            namespace: Target namespace
            pod_name: Name of the pod
            container_image: Container image to use
            resources: Resource requirements (CPU, memory)
            labels: Pod labels
        """
        try:
            resources_obj = None
            if resources:
                # If a single dict is provided, use it for both requests and limits
                resources_obj = client.V1ResourceRequirements(
                    requests=resources,
                    limits=resources
                )

            container = client.V1Container(
                name=pod_name,
                image=container_image,
                resources=resources_obj
            )

            pod = client.V1Pod(
                metadata=client.V1ObjectMeta(
                    name=pod_name,
                    labels=labels or {}
                ),
                spec=client.V1PodSpec(
                    containers=[container]
                )
            )

            return self.v1.create_namespaced_pod(namespace=namespace, body=pod)
        except ApiException as e:
            logging.error(f"Failed to create pod {pod_name}: {str(e)}")
            raise

    def delete_pod(self, namespace: str, pod_name: str):
        """Delete a pod"""
        try:
            return self.v1.delete_namespaced_pod(
                name=pod_name,
                namespace=namespace
            )
        except ApiException as e:
            logging.error(f"Failed to delete pod {pod_name}: {str(e)}")
            raise

    def get_pod(self, namespace: str, pod_name: str) -> client.V1Pod:
        """Get pod details"""
        try:
            return self.v1.read_namespaced_pod(
                name=pod_name,
                namespace=namespace
            )
        except ApiException as e:
            logging.error(f"Failed to get pod {pod_name}: {str(e)}")
            raise

    def list_pods(self, namespace: str = "default", label_selector: str = None) -> List[client.V1Pod]:
        """List pods in namespace"""
        try:
            return self.v1.list_namespaced_pod(
                namespace=namespace,
                label_selector=label_selector
            ).items
        except ApiException as e:
            logging.error(f"Failed to list pods in namespace {namespace}: {str(e)}")
            raise

    def get_pod_metrics(self, namespace: str, pod_name: str) -> Dict:
        """
        Get pod resource usage metrics
        Returns:
            Dict containing CPU and memory usage
        """
        try:
            metrics = self.metrics_api.get_namespaced_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                namespace=namespace,
                plural="pods",
                name=pod_name
            )
            return metrics
        except ApiException as e:
            logging.error(f"Failed to get metrics for pod {pod_name}: {str(e)}")
            raise

    def get_pod_logs(self, namespace: str, pod_name: str, container: str = None) -> str:
        """Get pod logs"""
        try:
            return self.v1.read_namespaced_pod_log(
                name=pod_name,
                namespace=namespace,
                container=container
            )
        except ApiException as e:
            logging.error(f"Failed to get logs for pod {pod_name}: {str(e)}")
            raise 