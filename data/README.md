# Dataset Description and Preprocessing

This project is based on the **CIC-IoT 2023 dataset**, published by the Canadian Institute for Cybersecurity (CIC).

🔗 Official source:  
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/

---

## Original Dataset

- Dataset: **CIC-IoT 2023**
- Format: CSV
- Granularity: Network traffic flows
- Characteristics:
    - Highly imbalanced
    - Multi-class
    - Includes multiple IoT attack families and benign traffic

---

## Subset Selection

Due to the large size of the original dataset, only a subset was used:

- Selected files:
  merged_01.csv → merged_10.csv
- Source directory: 
  Dataset/CSV/MERGED_CSV/

These 10 partitions were **merged into a single file**:

CICIOT2023.csv


This merged dataset originally contained **34 fine-grained attack subclasses**.

---

## Label Aggregation (Parent Classes)

To reduce label sparsity and better reflect realistic IDS deployment scenarios:

- Fine-grained subclasses were **grouped into parent attack families**
- This resulted in **15 main classes**, including:
    - BENIGN
    - MIRAI
    - DDOS
    - DOS
    - RECON
    - DNS_SPOOFING
    - BACKDOOR
    - XSS
    - BRUTEFORCE
    - etc.

The final processed dataset is referred to as:

CICIOT2023_PARENT.csv


---

## Class Distribution

The resulting dataset is **extremely imbalanced**, which reflects real-world IoT traffic:

- Majority classes (e.g., DDoS, Mirai) dominate the dataset
- Several attack types are rare or absent in some client partitions

This imbalance is intentionally preserved to evaluate:
- Model robustness
- Federated learning behavior under non-IID data
- IDS performance on rare attacks

---

## Data Availability

For **legal and practical reasons**, the dataset files are **not included** in this repository.

To reproduce the experiments:
1. Download the dataset from the official CIC website
2. Select `merged_01.csv` to `merged_10.csv`
3. Apply the preprocessing scripts provided in this repository
4. Generate `CICIOT2023_PARENT.csv`

---

## Reproducibility

All preprocessing, feature selection, data splitting, and label aggregation steps are:
- Fully documented
- Implemented in the provided Python scripts
- Reproducible from the original dataset

