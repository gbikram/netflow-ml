import argparse
import json
import os
import sys
import requests
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

PORT_NAMES = {
    80: "HTTP", 443: "HTTPS", 22: "SSH", 25: "SMTP", 53: "DNS",
    21: "FTP", 143: "IMAP", 110: "POP3", 23: "Telnet", 6881: "BitTorrent",
    5190: "AIM", 389: "LDAP", 135: "RPC", 445: "SMB", 3389: "RDP",
    5060: "SIP", 161: "SNMP", 179: "BGP", 993: "IMAPS", 995: "POP3S"
}

def ip_to_int(ip_str):
    try:
        octets = list(map(int, ip_str.split('.')))
        return (octets[0] << 24) + (octets[1] << 16) + (octets[2] << 8) + octets[3]
    except:
        return 0

def preprocess_data(csv_path):
    df = pd.read_csv(csv_path)
    features = df.drop(['Label', 'Attack'], axis=1)
    features['IPV4_SRC_ADDR'] = features['IPV4_SRC_ADDR'].apply(ip_to_int)
    features['IPV4_DST_ADDR'] = features['IPV4_DST_ADDR'].apply(ip_to_int)
    features = features.dropna()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    return df, scaled

def assign_cluster_name(cd):
    total = len(cd)
    attack_dist = cd['Attack'].value_counts()
    benign_count = attack_dist.get('Benign', 0)
    benign_ratio = benign_count / total

    top_port = cd['L4_DST_PORT'].value_counts().index[0]
    top_port_ratio = cd['L4_DST_PORT'].value_counts().iloc[0] / total
    top_proto = cd['PROTOCOL'].value_counts().index[0]
    avg_dur = cd['FLOW_DURATION_MILLISECONDS'].mean()
    internal_src = cd['IPV4_SRC_ADDR'].str.startswith('59.166.').mean()

    parts = []
    if benign_ratio < 0.3:
        parts.append(f"[{attack_dist.index[0]}]")
    elif benign_ratio < 0.8:
        parts.append("[Mixed]")
    else:
        parts.append("[Normal]")

    svc = PORT_NAMES.get(top_port, f"Port-{top_port}")
    if top_port_ratio > 0.3:
        parts.append(svc)
    else:
        for port, name in PORT_NAMES.items():
            if port in cd['L4_DST_PORT'].value_counts().head(3).index:
                parts.append(f"{name}+")
                break

    if top_proto == 17:
        parts.append("UDP")
    elif top_proto == 6:
        parts.append("TCP")

    if avg_dur > 300000:
        parts.append("(long)")
    elif avg_dur < 5000:
        parts.append("(short)")
    if internal_src < 0.5:
        parts.append("External")
    return " ".join(parts)

def main():
    parser = argparse.ArgumentParser(
        description="K-means clustering for NetFlow traffic analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s\n"
            "  %(prog)s --input NF-UNSW-NB15.csv --k 8\n"
            "  %(prog)s --model llama3.2 --no-llm\n"
            "  %(prog)s --sample 100000 --output results.csv\n"
        )
    )
    parser.add_argument("--input", default="./NF-UNSW-NB15.csv",
                        help="Path to the NetFlow CSV dataset (default: ./NF-UNSW-NB15.csv)")
    parser.add_argument("--k", type=int, default=5,
                        help="Number of clusters (default: 5)")
    parser.add_argument("--output", default="kmeans_results.csv",
                        help="Output file for cluster labels (default: kmeans_results.csv)")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "llama3.2"),
                        help="Ollama model for LLM summaries (default: llama3.2)")
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip LLM-generated cluster summaries")
    parser.add_argument("--random-state", type=int, default=42,
                        help="Random state for reproducibility (default: 42)")
    parser.add_argument("--sample", type=int, default=None,
                        help="Number of rows to sample (default: use all)")

    args = parser.parse_args()

    print(f"Loading dataset: {args.input}")
    df, scaled = preprocess_data(args.input)
    print(f"Dataset loaded. Shape: {df.shape}")

    if args.sample and args.sample < len(df):
        print(f"Sampling {args.sample} rows...")
        sample_idx = np.random.choice(len(df), args.sample, replace=False)
        df = df.iloc[sample_idx].reset_index(drop=True)
        scaled = scaled[sample_idx]
        print(f"Sampled shape: {df.shape}")

    print(f"Applying K-means (k={args.k})...")
    kmeans = KMeans(n_clusters=args.k, random_state=args.random_state)
    df['KMeans_Cluster'] = kmeans.fit_predict(scaled)
    print("K-means cluster counts:", np.unique(df['KMeans_Cluster'], return_counts=True))

    print("\n=== Cluster Summary Statistics ===")
    for cluster_id in sorted(df['KMeans_Cluster'].unique()):
        cd = df[df['KMeans_Cluster'] == cluster_id]
        name = assign_cluster_name(cd)
        print(f"\n--- Cluster {cluster_id}: {name} ({len(cd)} records) ---")
        print("Attack distribution:")
        print(cd['Attack'].value_counts())
        print(f"Protocol distribution: {cd['PROTOCOL'].value_counts().to_dict()}")
        print(f"Dst port distribution: {cd['L4_DST_PORT'].value_counts().head(10).to_dict()}")
        print(f"Src IPs (top 5): {cd['IPV4_SRC_ADDR'].value_counts().head(5).to_dict()}")
        print(f"Dst IPs (top 5): {cd['IPV4_DST_ADDR'].value_counts().head(5).to_dict()}")
        print(f"Unique src IPs: {cd['IPV4_SRC_ADDR'].nunique()}, Unique dst IPs: {cd['IPV4_DST_ADDR'].nunique()}")
        print(f"Avg flow duration (ms): {cd['FLOW_DURATION_MILLISECONDS'].mean():.1f}")
        print(f"Avg IN_BYTES: {cd['IN_BYTES'].mean():.1f}")
        print(f"Avg OUT_BYTES: {cd['OUT_BYTES'].mean():.1f}")

    # Build structured cluster data for LLM summary
    cluster_data_list = []
    for cluster_id in sorted(df['KMeans_Cluster'].unique()):
        cd = df[df['KMeans_Cluster'] == cluster_id]
        attack_dist = cd['Attack'].value_counts().to_dict()
        top_ports = cd['L4_DST_PORT'].value_counts().head(10).to_dict()
        top_src = cd['IPV4_SRC_ADDR'].value_counts().head(5).to_dict()
        top_dst = cd['IPV4_DST_ADDR'].value_counts().head(5).to_dict()
        cluster_data_list.append({
            "cluster_id": int(cluster_id),
            "record_count": int(len(cd)),
            "attack_distribution": {str(k): int(v) for k, v in attack_dist.items()},
            "protocol_distribution": {str(k): int(v) for k, v in cd['PROTOCOL'].value_counts().to_dict().items()},
            "top_ports": {str(k): int(v) for k, v in top_ports.items()},
            "top_src_ips": dict(top_src),
            "top_dst_ips": dict(top_dst),
            "unique_src_ips": int(cd['IPV4_SRC_ADDR'].nunique()),
            "unique_dst_ips": int(cd['IPV4_DST_ADDR'].nunique()),
            "avg_flow_duration_ms": round(float(cd['FLOW_DURATION_MILLISECONDS'].mean()), 1),
            "avg_in_bytes": round(float(cd['IN_BYTES'].mean()), 1),
            "avg_out_bytes": round(float(cd['OUT_BYTES'].mean()), 1),
        })

    if not args.no_llm:
        try:
            prompt = f"""You are a network traffic analyst. Below is K-means clustering results from a NetFlow dataset.
For each cluster, provide a concise 2-3 sentence human-readable summary covering:
- What kind of traffic this cluster represents
- Whether it is benign or malicious and why
- Notable patterns (ports, IPs, flow duration, byte volumes)

Clustering data (k={args.k}):
{json.dumps(cluster_data_list, indent=2)}"""
            resp = requests.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.3, "num_predict": 1000}
                },
                timeout=120
            )
            if resp.status_code == 200:
                result = resp.json()
                print("\n" + "=" * 60)
                print(f"OLLAMA ({args.model}) CLUSTER SUMMARIES")
                print("=" * 60)
                print(result["message"]["content"])
            else:
                print(f"\nOllama error ({resp.status_code}): {resp.text}")
        except requests.exceptions.ConnectionError:
            print("\nOllama not reachable. Is it running? Start with: ollama serve")
        except Exception as e:
            print(f"\nLLM summary unavailable: {e}")
    else:
        print("\nLLM summary skipped (--no-llm)")

    df[['KMeans_Cluster']].to_csv(args.output, index=False)
    print(f"\nResults saved to {args.output}")

if __name__ == "__main__":
    main()
