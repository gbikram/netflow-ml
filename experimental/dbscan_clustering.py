import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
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
    
    print("Applying DBSCAN...")
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    df['DBSCAN_Cluster'] = dbscan.fit_predict(scaled)
    print(f"DBSCAN clusters (excl noise): {len(set(df['DBSCAN_Cluster'])) - (1 if -1 in df['DBSCAN_Cluster'] else 0)}")
    print(f"Noise points: {(df['DBSCAN_Cluster'] == -1).sum()}")
    
    df[['DBSCAN_Cluster']].to_csv('dbscan_results.csv', index=False)
    print("Results saved to dbscan_results.csv")

if __name__ == "__main__":
    main()
