from kubernetes import client
from kubernetes.client.rest import ApiException
import logging
from typing import Dict, List, Optional

class NamespaceManager:
    def __init__(self, k8s_client):
        self.v1 = k8s_client.v1

    def create_namespace(self, name: str, labels: Dict = None) -> client.V1Namespace:
        """
        Create a new namespace
        Args:
            name: Namespace name
            labels: Namespace labels
        """
        try:
            namespace = client.V1Namespace(
                metadata=client.V1ObjectMeta(
                    name=name,
                    labels=labels or {}
                )
            )
            return self.v1.create_namespace(body=namespace)
        except ApiException as e:
            logging.error(f"Failed to create namespace {name}: {str(e)}")
            raise

    def delete_namespace(self, name: str):
        """Delete a namespace"""
        try:
            return self.v1.delete_namespace(name=name)
        except ApiException as e:
            logging.error(f"Failed to delete namespace {name}: {str(e)}")
            raise

    def get_namespace(self, name: str) -> client.V1Namespace:
        """Get namespace details"""
        try:
            return self.v1.read_namespace(name=name)
        except ApiException as e:
            logging.error(f"Failed to get namespace {name}: {str(e)}")
            raise

    def list_namespaces(self, label_selector: str = None) -> List[client.V1Namespace]:
        """List all namespaces"""
        try:
            return self.v1.list_namespace(label_selector=label_selector).items
        except ApiException as e:
            logging.error(f"Failed to list namespaces: {str(e)}")
            raise

    def update_namespace_labels(self, name: str, labels: Dict):
        """Update namespace labels"""
        try:
            return self.v1.patch_namespace(
                name=name,
                body={"metadata": {"labels": labels}}
            )
        except ApiException as e:
            logging.error(f"Failed to update namespace {name} labels: {str(e)}")
            raise 