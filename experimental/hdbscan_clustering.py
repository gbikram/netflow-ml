import pandas as pd
import numpy as np
import hdbscan
from sklearn.preprocessing import StandardScaler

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

def main():
    df, scaled = preprocess_data('./NF-UNSW-NB15.csv')
    
    print("Applying HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5)
    df['HDBSCAN_Cluster'] = clusterer.fit_predict(scaled)
    
    print(f"HDBSCAN clusters (excl noise): {len(set(df['HDBSCAN_Cluster'])) - (1 if -1 in df['HDBSCAN_Cluster'] else 0)}")
    print(f"Noise points: {(df['HDBSCAN_Cluster'] == -1).sum()}")
    
    df[['HDBSCAN_Cluster']].to_csv('hdbscan_results.csv', index=False)
    print("Results saved to hdbscan_results.csv")

if __name__ == "__main__":
    main()
