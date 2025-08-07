import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import matplotlib.cm as cm
import os

def generate_dbscan_plot(eps, min_samples, output_path='static/dbscan_result.png'):
    X, _ = make_moons(n_samples=200, noise=0.08, random_state=42)
    df = pd.DataFrame(X, columns=['X', 'Y'])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[['X', 'Y']])
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_scaled)
    df['Cluster'] = labels
    unique_labels = np.unique(labels)
    colors = cm.rainbow(np.linspace(0, 1, len(unique_labels)))
    plt.figure(figsize=(8, 6))
    for label, color in zip(unique_labels, colors):
        cluster_data = df[df['Cluster'] == label]
        color = 'black' if label == -1 else color
        plt.scatter(cluster_data['X'], cluster_data['Y'], c=[color], label=f'{"Noise" if label == -1 else f"Cluster {label}"}', edgecolor='k')
    plt.legend()
    plt.title(f'DBSCAN Result (eps={eps}, min_samples={min_samples})')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()
