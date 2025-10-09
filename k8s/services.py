from kubernetes import client
from kubernetes.client.rest import ApiException
import logging
from typing import Dict, List, Optional

class ServiceManager:
    def __init__(self, k8s_client):
        self.v1 = k8s_client.v1

    def create_service(self, namespace: str, name: str, selector: Dict,
                      ports: List[Dict], service_type: str = "ClusterIP") -> client.V1Service:
        """
        Create a new service
        Args:
            namespace: Target namespace
            name: Service name
            selector: Pod selector labels
            ports: List of port configurations
            service_type: Type of service (ClusterIP, NodePort, LoadBalancer)
        """
        try:
            service_ports = [
                client.V1ServicePort(
                    port=port["port"],
                    target_port=port.get("target_port", port["port"]),
                    protocol=port.get("protocol", "TCP"),
                    name=port.get("name", f"port-{port['port']}")
                )
                for port in ports
            ]

            service = client.V1Service(
                metadata=client.V1ObjectMeta(name=name),
                spec=client.V1ServiceSpec(
                    selector=selector,
                    ports=service_ports,
                    type=service_type
                )
            )

            return self.v1.create_namespaced_service(
                namespace=namespace,
                body=service
            )
        except ApiException as e:
            logging.error(f"Failed to create service {name}: {str(e)}")
            raise

    def delete_service(self, namespace: str, name: str):
        """Delete a service"""
        try:
            return self.v1.delete_namespaced_service(
                name=name,
                namespace=namespace
            )
        except ApiException as e:
            logging.error(f"Failed to delete service {name}: {str(e)}")
            raise

    def get_service(self, namespace: str, name: str) -> client.V1Service:
        """Get service details"""
        try:
            return self.v1.read_namespaced_service(
                name=name,
                namespace=namespace
            )
        except ApiException as e:
            logging.error(f"Failed to get service {name}: {str(e)}")
            raise

    def list_services(self, namespace: str = "default", label_selector: str = None) -> List[client.V1Service]:
        """List services in namespace"""
        try:
            return self.v1.list_namespaced_service(
                namespace=namespace,
                label_selector=label_selector
            ).items
        except ApiException as e:
            logging.error(f"Failed to list services in namespace {namespace}: {str(e)}")
            raise

    def update_service(self, namespace: str, name: str, ports: List[Dict]):
        """Update service ports"""
        try:
            service_ports = [
                client.V1ServicePort(
                    port=port["port"],
                    target_port=port.get("target_port", port["port"]),
                    protocol=port.get("protocol", "TCP"),
                    name=port.get("name", f"port-{port['port']}")
                )
                for port in ports
            ]

            return self.v1.patch_namespaced_service(
                name=name,
                namespace=namespace,
                body={"spec": {"ports": service_ports}}
            )
        except ApiException as e:
            logging.error(f"Failed to update service {name}: {str(e)}")
            raise

    def list_services(self, namespace: str) -> List[client.V1Service]:
        """List all services in a namespace"""
        try:
            return self.v1.list_namespaced_service(namespace).items
        except ApiException as e:
            logging.error(f"Failed to list services in namespace {namespace}: {e}")
            raise