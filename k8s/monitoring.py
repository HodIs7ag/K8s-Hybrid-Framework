from kubernetes import client
from kubernetes.client.rest import ApiException
import logging
from typing import Dict, List, Optional
import time

class ResourceMonitor:
    def __init__(self, k8s_client):
        self.v1 = k8s_client.v1
        self.metrics_api = k8s_client.metrics_api

    def get_node_metrics(self, node_name: str) -> Dict:
        """
        Get resource metrics for a specific node
        Returns:
            Dict containing CPU and memory usage
        """
        try:
            metrics = self.metrics_api.get_cluster_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                plural="nodes",
                name=node_name
            )
            return metrics
        except ApiException as e:
            logging.error(f"Failed to get metrics for node {node_name}: {str(e)}")
            raise

    def get_all_nodes_metrics(self) -> List[Dict]:
        """Get resource metrics for all nodes"""
        try:
            metrics = self.metrics_api.list_cluster_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                plural="nodes"
            )
            return metrics["items"]
        except ApiException as e:
            logging.error(f"Failed to get metrics for all nodes: {str(e)}")
            raise

    def get_node_resources(self, node_name: str) -> Dict:
        """
        Get total allocatable resources for a node
        Returns:
            Dict containing CPU and memory capacity
        """
        try:
            node = self.v1.read_node(node_name)
            return {
                "cpu": node.status.allocatable["cpu"],
                "memory": node.status.allocatable["memory"],
                "pods": node.status.allocatable["pods"]
            }
        except ApiException as e:
            logging.error(f"Failed to get resources for node {node_name}: {str(e)}")
            raise

    def get_all_nodes_resources(self) -> Dict[str, Dict]:
        """Get total allocatable resources for all nodes"""
        try:
            nodes = self.v1.list_node()
            return {
                node.metadata.name: {
                    "cpu": node.status.allocatable["cpu"],
                    "memory": node.status.allocatable["memory"],
                    "pods": node.status.allocatable["pods"]
                }
                for node in nodes.items
            }
        except ApiException as e:
            logging.error(f"Failed to get resources for all nodes: {str(e)}")
            raise

    def get_pod_resource_usage(self, namespace: str, pod_name: str) -> Dict:
        """
        Get current resource usage for a pod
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
            logging.error(f"Failed to get resource usage for pod {pod_name}: {str(e)}")
            raise

    def get_namespace_resource_usage(self, namespace: str) -> Dict:
        """
        Get total resource usage for all pods in a namespace
        Returns:
            Dict containing total CPU and memory usage
        """
        try:
            metrics = self.metrics_api.list_namespaced_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                namespace=namespace,
                plural="pods"
            )
            
            total_cpu = 0
            total_memory = 0
            
            for pod in metrics["items"]:
                for container in pod["containers"]:
                    # Convert CPU from nanocores to cores
                    total_cpu += float(container["usage"]["cpu"].replace("n", "")) / 1000000000
                    # Convert memory from bytes to Mi
                    total_memory += float(container["usage"]["memory"].replace("Ki", "")) / 1024
            
            return {
                "cpu": f"{total_cpu:.2f}",
                "memory": f"{total_memory:.2f}Mi"
            }
        except ApiException as e:
            logging.error(f"Failed to get resource usage for namespace {namespace}: {str(e)}")
            raise

    def monitor_resource_usage(self, namespace: str, interval: int = 60, duration: int = 3600):
        """
        Monitor resource usage over time
        Args:
            namespace: Target namespace
            interval: Monitoring interval in seconds
            duration: Total monitoring duration in seconds
        """
        start_time = time.time()
        end_time = start_time + duration
        
        while time.time() < end_time:
            try:
                usage = self.get_namespace_resource_usage(namespace)
                logging.info(f"Resource usage in namespace {namespace}: {usage}")
                time.sleep(interval)
            except Exception as e:
                logging.error(f"Error during resource monitoring: {str(e)}")
                break 