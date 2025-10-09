# K8sGAI - AI-based Hybrid Orchestrator in Edge Computing

K8sGAI is a Kubernetes scheduler implementation based on the GAIKUBE paper, designed to optimize AI/ML workload scheduling in Kubernetes clusters. This project was tested on a K3s Raspberry Pi cluster with 3 nodes (1 master and two agent nodes).

## Architecture

![Architecture Diagram](system-arch.png)

## Features
- **Hybrid Orchestration Strategy** — Combines proactive AI-based forecasting with reactive orchestration.  
- **CPU & Memory-Aware Scheduling** — Integrates both CPU and memory utilization metrics to prevent resource exhaustion and improve reliability.  
- **TimesFM-Based Prediction** — Employs Google’s Time Series Foundation Model to forecast workload and resource usage trends.  


## Prerequisites

It is recommended to use a virtual environment to manage the dependencies.

1.  **Create a virtual environment:**

    ```bash
    python -m venv venv
    source venv/bin/activate
    ```

2.  **Install the required packages:**

    ```bash
    pip install -r requirements.txt
    ```

## Setup and Usage

### 1. Configure the Environment

Before running the orchestrator, you need to configure your environment in `configs.json`.

1.  **Select Kubernetes Context:**
    Choose the appropriate context for your cluster (e.g., `k3s`, `minikube`). You can add other contexts with their respective configuration files.

    ```json
    "current_context": "k3s",
    "contexts": {
        "minikube": {
            "kubeconfig_path": null
        },
        "k3s": {
            "kubeconfig_path": "./k3s.yaml",
            "host": "<your-cluster-ip>"
        }
    }
    ```

2.  **Update Node and Model Distribution:**
    Update the `nodes` section in `configs.json` to reflect the number of available nodes in your cluster and how you want to distribute the models.

### 2. Setup the Cluster

1.  **Test Cluster Connection:**
    Run the `cluster_setup.py` script in test mode to ensure that the connection to your cluster is set up correctly.

    ```bash
    python cluster_setup.py --test
    ```

2.  **Initialize Deployments and Services:**
    If the test passes, run the script in normal mode. This will create the initial deployments and services for your models.

    ```bash
    python cluster_setup.py
    ```

    During this process, the NodePort numbers for the services will be printed. **Save these port numbers**, as you will need them for the next step.

### 3. Configure the Simulator

Update `simulator.py` with the IP addresses and the NodePort numbers you saved from the previous step to enable access to the different services.

### 4. Run an Experiment

1.  **Run the Simulator:**
    Start the simulator to make sure that requests and responses are successful.

    ```bash
    python simulator.py
    ```

2.  **Run the Orchestrator:**
    Set the desired operating configurations in `configs.json` and then run the orchestrator.

    ```bash
    python orchestrator.py
    ```

It is recommended to run the simulator from a different machine than the one where the orchestrator is operating.


## License and Attribution

This framework is released under the MIT License.

This project includes modifications and components inspired by
[GAIKube](https://github.com/BabarAli93/GAIKube) © 2024 Babar Ali, licensed under the BSD 3-Clause License.
