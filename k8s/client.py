import json
from kubernetes import client, config
from kubernetes.client.rest import ApiException
import logging

class K8sClient:
    def __init__(self):
        try:
            with open('configs.json', 'r') as f:
                configs = json.load(f)
            
            self.current_context = configs.get('current_context', 'minikube')
            context_config = configs.get('contexts', {}).get(self.current_context, {})
            kubeconfig_path = context_config.get('kubeconfig_path')
            self.host = context_config.get('host')

            if kubeconfig_path:
                logging.info(f"Loading kubeconfig from: {kubeconfig_path}")
                config.load_kube_config(config_file=kubeconfig_path)
            else:
                logging.info("Loading default kubeconfig")
                config.load_kube_config()
            
            # Initialize API clients
            self.v1 = client.CoreV1Api()
            self.apps_v1 = client.AppsV1Api()
            self.batch_v1 = client.BatchV1Api()
            self.metrics_api = client.CustomObjectsApi()
            
            logging.info("Successfully initialized Kubernetes client")
        except Exception as e:
            logging.error(f"Failed to initialize Kubernetes client: {str(e)}")
            raise

    def get_cluster_info(self):
        try:
            version = self.v1.get_api_resources()
            nodes = self.v1.list_node()
            return {
                "version": version,
                "nodes": nodes
            }
        except ApiException as e:
            logging.error(f"Failed to get cluster info: {str(e)}")
            raise 