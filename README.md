# Federated Learning-Based Intrusion Detection System for IoT Networks

## Overview

This project presents a **privacy-preserving Intrusion Detection System (IDS) for IoT networks** based on **Federated Learning (FL)**.  
The proposed system enables multiple IoT gateways (clients) to collaboratively train a global deep learning model **without sharing raw network traffic data**, addressing both **security** and **data privacy** constraints.

The solution combines:
- **Federated Averaging (FedAvg)**
- A **hybrid CNN–LSTM architecture**
- **Feature selection via Chimp Optimization**
- A **realistic non-IID data distribution** across clients

The system is evaluated on the **CIC-IoT 2023 dataset** and demonstrates stable convergence and competitive performance in highly imbalanced and heterogeneous environments.

---

## Objectives

- Design a **federated IDS** suitable for distributed IoT environments
- Preserve **data privacy** by avoiding centralized data collection
- Handle **non-IID and highly imbalanced data**
- Evaluate both **global model generalization** and **local gateway performance**
- Compare results with **state-of-the-art FL-based IDS approaches**

---

## System Architecture

![Federated Learning-based IDS system architecture](images/system_architecture.jpeg)


Each client:
- Receives the **aggregated global model**
- Trains locally on **50,000 samples**
- Evaluates on **10,000 local test samples**
- Sends updated weights to the server

---

## Model Description

### CNN–LSTM Architecture

- **CNN layers**: extract spatial patterns from network traffic features
- **LSTM layers**: capture temporal dependencies in sequential traffic data
- **Fully connected layers**: perform multi-class classification

This hybrid design is particularly suited for **IoT traffic analysis**, where attacks often exhibit temporal behavior.

---

### Feature Selection (Chimp Optimization)

To reduce dimensionality and noise:
- A **Chimp Optimization Algorithm** is used inspired by the research article "An optimal federated learning-based intrusion detection for IoT environment" Found in https://www.nature.com/articles/s41598-025-93501-8
- Improves convergence stability
- Reduces computational cost
- Enhances generalization under FL constraints

---

## Federated Learning Setup

- **Algorithm**: FedAvg
- **Clients**: Multiple IoT gateways
- **Data distribution**: Non-IID (random index-based partitioning)
- **Rounds**: 20 FL rounds
- **Privacy**: Raw data never leaves clients

---

## Evaluation Strategy

### Global Evaluation
- Performed on a **held-out global test set**
- Represents real deployment with unseen, heterogeneous traffic

### Local Evaluation
- Each client evaluates the model **after local training**
- Metrics are averaged across clients per round
- Reflects **real IDS behavior at gateways**

### Metrics Used
- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1-score (weighted)
- Per-class precision, recall, and F1-score

---

## Key Results

### Global Performance
- Rapid convergence after the first FL rounds
- Stable performance across rounds
- **~78–80% weighted F1-score** on global test data

### Local Performance
- Higher than global metrics (expected in non-IID settings)
- Confirms effectiveness of IDS at individual gateways

### Per-Class Analysis
- Excellent detection for majority attack classes
- Near-perfect F1-scores for dominant attacks (e.g., DDoS, Mirai)
- Poor performance on extremely rare classes due to severe imbalance

---

## Limitations

- **Extreme class imbalance** limits detection of rare attacks
- **Non-IID distributions** challenge global generalization
- **Communication overhead** inherent to FL
- Dataset originates from a **simulated environment**

These limitations reflect **realistic constraints** in IoT deployments.

---

## Comparison with State of the Art

The proposed system:
- Competes with recent FL-based IDS approaches
- Uses a **more realistic non-IID setting**
- Combines **feature optimization + deep temporal modeling**
- Trades maximal accuracy for **privacy, scalability, and robustness**

---

## Report

### A detailed academic report describing:

- Methodology
- Experimental setup
- Results and discussion
- Comparison with existing work

### is available in:

- report/Federated_IoT_IDS_Report.pdf





