# NetFlow ML — K-means Clustering for Network Traffic Analysis

Clusters NetFlow records from the UNSW-NB15 dataset using K-means, generates per-cluster statistics (attack types, ports, IPs, flow duration, byte volumes), and optionally produces human-readable summaries via a local Ollama LLM.

## Requirements

```bash
python3 -m venv venv && source venv/bin/activate
pip install pandas numpy scikit-learn requests
```

For LLM summaries (optional): [install Ollama](https://ollama.com) and pull a model:
```bash
ollama pull llama3.2
```

## Usage

```bash
source venv/bin/activate
python kmeans_clustering.py [OPTIONS]
```

### Options

| Argument | Default | Description |
|---|---|---|
| `--input` | `./NF-UNSW-NB15.csv` | Path to the NetFlow CSV |
| `--k` | `5` | Number of clusters |
| `--output` | `kmeans_results.csv` | Output file for cluster labels |
| `--model` | `llama3.2` (or `$OLLAMA_MODEL`) | Ollama model for LLM summaries |
| `--no-llm` | — | Skip LLM-generated summaries |
| `--random-state` | `42` | Random seed for reproducibility |
| `--sample` | all rows | Number of rows to sample (faster testing) |

### Examples

Basic run with all defaults:
```bash
python kmeans_clustering.py
```

Specify input and cluster count:
```bash
python kmeans_clustering.py --input NF-UNSW-NB15.csv --k 8
```

Fast test with a subset of data:
```bash
python kmeans_clustering.py --sample 100000 --k 3 --no-llm
```

Use a different Ollama model:
```bash
python kmeans_clustering.py --model phi3:mini
```

## Sample Output

```
$ python kmeans_clustering.py --sample 50000 --k 3 --no-llm

Loading dataset: ./NF-UNSW-NB15.csv
Dataset loaded. Shape: (1623119, 14)
Sampling 50000 rows...
Applying K-means (k=3)...

K-means cluster counts: (array([0, 1, 2]), array([13570, 18398, 18032]))

=== Cluster Summary Statistics ===

--- Cluster 0: [Normal] DNS UDP (short) (13570 records) ---
Attack distribution:
Attack
Benign            13488
Fuzzers              28
Reconnaissance       20
...
Protocol distribution: {17: 13465, 6: 105}
Dst port distribution: {53: 11542, 111: 892, ...}
Src IPs (top 5): {'59.166.0.0': 1458, '59.166.0.2': 1457, ...}
Avg flow duration (ms): 3387.1
Avg IN_BYTES: 312.2
Avg OUT_BYTES: 201.3

--- Cluster 1: [Normal] HTTP+ TCP (18398 records) ---
...

--- Cluster 2: [Exploits] SMTP TCP External (18032 records) ---
...

Results saved to kmeans_results.csv
```

With LLM summaries enabled:
```bash
python kmeans_clustering.py --model llama3.2
```

## Experimental Scripts

The `experimental/` folder contains DBSCAN and HDBSCAN variants for reference:
- `experimental/dbscan_clustering.py`
- `experimental/hdbscan_clustering.py` (requires `pip install hdbscan`)

## Dataset

The [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) dataset contains synthetic NetFlow records with labeled attack types.
