"""
Graph Feature Extractor for Sysmon Events

Builds and extracts features from process/entity interaction graphs:
- Process tree (parent-child relationships)
- Network connection graphs
- File access bipartite graphs
- Registry modification graphs
- Graph embeddings (Node2Vec, GraphSAGE-ready features)
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Set
from dataclasses import dataclass
from collections import defaultdict, Counter
import networkx as nx
from sklearn.preprocessing import StandardScaler


@dataclass
class GraphConfig:
    max_nodes: int = 10000
    edge_types: List[str] = None  # process_tree, network, file, registry
    embedding_dim: int = 64
    random_walk_length: int = 10
    num_walks: int = 20

    def __post_init__(self):
        if self.edge_types is None:
            self.edge_types = ["process_tree", "network", "file", "registry"]


class GraphFeatureExtractor:
    """
    Extract graph-based features from Sysmon events.

    Constructs heterogeneous graphs:
    - Nodes: processes, users, files, IPs, registries
    - Edges: process_tree (parent->child), network (proc->IP), file (proc->file), registry (proc->reg)

    Features per user:
    - Graph statistics (density, clustering, centrality)
    - Node degree distributions
    - Subgraph counts (motifs)
    - Graph embeddings (Node2Vec-style)
    - Temporal graph snapshots
    """

    def __init__(self, config: Optional[GraphConfig] = None):
        self.config = config or GraphConfig()
        self.feature_names: List[str] = []
        self.scaler = StandardScaler()
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "GraphFeatureExtractor":
        """Learn feature names and scaling from data"""
        self.feature_names = self._get_feature_names()
        features = self._raw_features(df)
        if not features.empty:
            self.scaler.fit(features[self.feature_names])
            self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract graph features using the training scaler."""
        if df.empty:
            return pd.DataFrame()
        if not self._fitted:
            raise RuntimeError("Fit graph features on the training data first.")
        result = self._raw_features(df)
        result[self.feature_names] = self.scaler.transform(result[self.feature_names])
        return result

    def _raw_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        features_list = []
        for user, user_df in df.groupby("user"):
            user_features = self._extract_single_user_features(user_df)
            user_features["user"] = user
            features_list.append(user_features)

        result = pd.concat(features_list, ignore_index=True)
        return result.reindex(columns=["user", *self.feature_names], fill_value=0.0).fillna(0.0)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def _extract_single_user_features(self, user_df: pd.DataFrame) -> pd.DataFrame:
        """Build graph and extract features for a single user"""
        if user_df.empty:
            return pd.DataFrame([{name: 0.0 for name in self._get_feature_names()}])

        user_df = user_df.sort_values("timestamp").reset_index(drop=True)

        # Build heterogeneous graph
        G = self._build_graph(user_df)

        if G.number_of_nodes() == 0:
            return pd.DataFrame([{name: 0.0 for name in self._get_feature_names()}])

        features = {}

        # Basic graph stats
        features["num_nodes"] = G.number_of_nodes()
        features["num_edges"] = G.number_of_edges()
        features["density"] = nx.density(G) if G.number_of_nodes() > 1 else 0.0
        features["avg_clustering"] = nx.average_clustering(nx.Graph(G)) if G.number_of_nodes() > 2 else 0.0

        # Degree statistics
        degrees = [d for _, d in G.degree()]
        features["degree_mean"] = float(np.mean(degrees)) if degrees else 0.0
        features["degree_std"] = float(np.std(degrees)) if degrees else 0.0
        features["degree_max"] = float(np.max(degrees)) if degrees else 0.0
        features["degree_min"] = float(np.min(degrees)) if degrees else 0.0

        # Centrality measures (sampled for large graphs)
        if G.number_of_nodes() <= 500:
            try:
                deg_cent = nx.degree_centrality(G)
                features["cent_degree_mean"] = float(np.mean(list(deg_cent.values())))
                features["cent_degree_max"] = float(np.max(list(deg_cent.values())))

                bet_cent = nx.betweenness_centrality(G, k=min(100, G.number_of_nodes()), seed=0)
                features["cent_between_mean"] = float(np.mean(list(bet_cent.values())))
                features["cent_between_max"] = float(np.max(list(bet_cent.values())))
            except (nx.NetworkXException, ValueError):
                features["cent_degree_mean"] = 0.0
                features["cent_degree_max"] = 0.0
                features["cent_between_mean"] = 0.0
                features["cent_between_max"] = 0.0
        else:
            features["cent_degree_mean"] = 0.0
            features["cent_degree_max"] = 0.0
            features["cent_between_mean"] = 0.0
            features["cent_between_max"] = 0.0

        # Connected components
        undirected = G.to_undirected()
        components = list(nx.connected_components(undirected))
        features["num_components"] = len(components)
        features["largest_component_size"] = max(len(c) for c in components) if components else 0
        features["component_size_ratio"] = features["largest_component_size"] / max(1, G.number_of_nodes())

        # Edge type distribution
        edge_types = [edge.get("type", "unknown") for _, _, edge in G.edges(data=True)]
        type_counts = Counter(edge_types)
        for etype in self.config.edge_types:
            features[f"edge_{etype}_count"] = type_counts.get(etype, 0)
            features[f"edge_{etype}_ratio"] = type_counts.get(etype, 0) / max(1, G.number_of_edges())

        # Process tree specific features
        tree_features = self._extract_process_tree_features(user_df)
        features.update(tree_features)

        # Network graph features
        net_features = self._extract_network_features(user_df)
        features.update(net_features)

        # File access features
        file_features = self._extract_file_features(user_df)
        features.update(file_features)

        # Temporal graph features
        temp_features = self._extract_temporal_graph_features(user_df)
        features.update(temp_features)

        return pd.DataFrame([features])

    def _build_graph(self, user_df: pd.DataFrame) -> nx.MultiDiGraph:
        """Build heterogeneous graph from user events"""
        G = nx.MultiDiGraph()

        # Track nodes
        process_nodes: Set[str] = set()
        file_nodes: Set[str] = set()
        ip_nodes: Set[str] = set()
        reg_nodes: Set[str] = set()

        for _, row in user_df.iterrows():
            proc_guid = row.get("process_guid")
            parent_guid = row.get("parent_process_guid")
            proc_guid = proc_guid if pd.notna(proc_guid) else ""
            parent_guid = parent_guid if pd.notna(parent_guid) else ""
            event_id = row.get("event_id", 0)

            # Process nodes
            if proc_guid:
                process_nodes.add(proc_guid)
                G.add_node(proc_guid, type="process", image=row.get("image", ""))

            if parent_guid:
                process_nodes.add(parent_guid)
                G.add_node(parent_guid, type="process", image=row.get("parent_image", ""))

            # Edge: process tree (Event ID 1)
            if event_id == 1 and proc_guid and parent_guid:
                G.add_edge(parent_guid, proc_guid, type="process_tree", timestamp=row["timestamp"])

            # Edge: network connection (Event ID 3)
            if event_id == 3:
                dest_ip = row.get("destination_ip", "")
                if pd.notna(dest_ip) and dest_ip and proc_guid:
                    ip_node = f"ip:{dest_ip}"
                    ip_nodes.add(ip_node)
                    G.add_node(ip_node, type="ip", address=dest_ip)
                    G.add_edge(proc_guid, ip_node, type="network",
                               port=row.get("destination_port", 0),
                               protocol=row.get("protocol", ""),
                               timestamp=row["timestamp"])

            # Edge: file access (Event ID 11, 23)
            if event_id in [11, 23]:
                target_file = row.get("target_filename", "")
                if pd.notna(target_file) and target_file and proc_guid:
                    file_node = f"file:{target_file}"
                    file_nodes.add(file_node)
                    G.add_node(file_node, type="file", path=target_file)
                    G.add_edge(proc_guid, file_node, type="file",
                               operation="create" if event_id == 11 else "modify",
                               timestamp=row["timestamp"])

            # Edge: registry (Event ID 12, 13, 14)
            if event_id in [12, 13, 14]:
                target_obj = row.get("target_object", "")
                if pd.notna(target_obj) and target_obj and proc_guid:
                    reg_node = f"reg:{target_obj}"
                    reg_nodes.add(reg_node)
                    G.add_node(reg_node, type="registry", path=target_obj)
                    G.add_edge(proc_guid, reg_node, type="registry",
                               operation=["set", "delete", "rename"][event_id - 12],
                               timestamp=row["timestamp"])

        return G

    def _extract_process_tree_features(self, user_df: pd.DataFrame) -> Dict[str, float]:
        """Extract process tree specific features"""
        features = {}

        # Build process tree
        tree_edges = user_df[user_df["event_id"] == 1][["parent_process_guid", "process_guid"]].dropna()
        if tree_edges.empty:
            return {k: 0.0 for k in [
                "tree_depth_max", "tree_depth_mean", "tree_branching_max",
                "tree_branching_mean", "tree_width_max", "unique_parents"
            ]}

        # Build adjacency
        children = defaultdict(list)
        parents = {}
        for _, row in tree_edges.iterrows():
            children[row["parent_process_guid"]].append(row["process_guid"])
            parents[row["process_guid"]] = row["parent_process_guid"]

        # Find roots
        roots = [p for p in children.keys() if p not in parents]

        # Compute depths
        depths = {}
        stack = [(root, 0) for root in roots]
        while stack:
            node, depth = stack.pop()
            if node not in depths:
                depths[node] = depth
                stack.extend((child, depth + 1) for child in children.get(node, []))

        depth_values = list(depths.values())
        features["tree_depth_max"] = float(np.max(depth_values)) if depth_values else 0.0
        features["tree_depth_mean"] = float(np.mean(depth_values)) if depth_values else 0.0

        # Branching factor
        branching = [len(children.get(n, [])) for n in depths.keys()]
        features["tree_branching_max"] = float(np.max(branching)) if branching else 0.0
        features["tree_branching_mean"] = float(np.mean(branching)) if branching else 0.0

        # Width per level
        level_counts = Counter(depths.values())
        features["tree_width_max"] = float(np.max(list(level_counts.values()))) if level_counts else 0.0

        features["unique_parents"] = float(len(set(parents.values())))

        return features

    def _extract_network_features(self, user_df: pd.DataFrame) -> Dict[str, float]:
        """Extract network connection features"""
        features = {}
        net_df = user_df[user_df["event_id"] == 3].dropna(subset=["destination_ip"])

        if net_df.empty:
            return {k: 0.0 for k in [
                "net_unique_ips", "net_unique_ports", "net_external_ratio",
                "net_unique_protocols", "net_avg_connections_per_process"
            ]}

        features["net_unique_ips"] = float(net_df["destination_ip"].nunique())
        features["net_unique_ports"] = float(net_df["destination_port"].nunique()) if "destination_port" in net_df else 0.0
        features["net_unique_protocols"] = float(net_df["protocol"].nunique()) if "protocol" in net_df else 0.0

        # Internal vs external IPs
        def is_internal(ip: str) -> bool:
            try:
                parts = list(map(int, ip.split(".")))
                return (parts[0] == 10) or \
                       (parts[0] == 172 and 16 <= parts[1] <= 31) or \
                       (parts[0] == 192 and parts[1] == 168) or \
                       (parts[0] == 127)
            except (AttributeError, IndexError, ValueError):
                return False

        external_count = sum(1 for ip in net_df["destination_ip"] if not is_internal(ip))
        features["net_external_ratio"] = external_count / max(1, len(net_df))

        # Connections per process
        proc_connections = net_df.groupby("process_guid").size()
        features["net_avg_connections_per_process"] = float(np.mean(proc_connections)) if len(proc_connections) > 0 else 0.0

        return features

    def _extract_file_features(self, user_df: pd.DataFrame) -> Dict[str, float]:
        """Extract file access features"""
        features = {}
        file_df = user_df[user_df["event_id"].isin([11, 23])].dropna(subset=["target_filename"])

        if file_df.empty:
            return {k: 0.0 for k in [
                "file_unique_paths", "file_unique_extensions", "file_temp_ratio",
                "file_system32_ratio", "file_user_profile_ratio", "file_avg_per_process"
            ]}

        features["file_unique_paths"] = float(file_df["target_filename"].nunique())

        # Extensions
        extensions = file_df["target_filename"].str.extract(r'\.([a-zA-Z0-9]+)$')[0].dropna()
        features["file_unique_extensions"] = float(extensions.nunique())

        # Suspicious paths
        temp_count = file_df["target_filename"].str.contains(r"(?i)(?:temp|tmp|appdata\\local\\temp)", regex=True).sum()
        features["file_temp_ratio"] = temp_count / max(1, len(file_df))

        sys32_count = file_df["target_filename"].str.contains(r"(?i)system32", regex=True).sum()
        features["file_system32_ratio"] = sys32_count / max(1, len(file_df))

        profile_count = file_df["target_filename"].str.contains(r"(?i)users\\[^\\]+", regex=True).sum()
        features["file_user_profile_ratio"] = profile_count / max(1, len(file_df))

        proc_files = file_df.groupby("process_guid").size()
        features["file_avg_per_process"] = float(np.mean(proc_files)) if len(proc_files) > 0 else 0.0

        return features

    def _extract_temporal_graph_features(self, user_df: pd.DataFrame) -> Dict[str, float]:
        """Extract temporal graph evolution features"""
        features = {}

        if len(user_df) < 10:
            return {k: 0.0 for k in [
                "temp_graph_growth_rate", "temp_edge_burst_max",
                "temp_new_nodes_per_window", "temp_component_stability"
            ]}

        # Split into time windows
        user_df = user_df.sort_values("timestamp")
        timestamps = user_df["timestamp"].values.astype("datetime64[ns]")
        window_size = ((timestamps[-1] - timestamps[0]) / np.timedelta64(1, "ns") + 1) / 10
        if window_size < 60:
            window_size = 3600  # 1 hour default

        windows = []
        for i in range(10):
            start = timestamps[0] + np.timedelta64(int(i * window_size), 'ns')
            end = timestamps[0] + np.timedelta64(int((i + 1) * window_size), 'ns')
            w_df = user_df[(user_df["timestamp"] >= start) & (user_df["timestamp"] < end)]
            if len(w_df) > 0:
                G = self._build_graph(w_df)
                windows.append({
                    "nodes": G.number_of_nodes(),
                    "edges": G.number_of_edges(),
                    "components": nx.number_connected_components(G.to_undirected()) if G.number_of_nodes() > 0 else 0
                })

        if len(windows) < 2:
            return {k: 0.0 for k in [
                "temp_graph_growth_rate", "temp_edge_burst_max",
                "temp_new_nodes_per_window", "temp_component_stability"
            ]}

        nodes = [w["nodes"] for w in windows]
        edges = [w["edges"] for w in windows]
        components = [w["components"] for w in windows]

        features["temp_graph_growth_rate"] = float((nodes[-1] - nodes[0]) / max(1, nodes[0])) if nodes[0] > 0 else 0.0
        features["temp_edge_burst_max"] = float(np.max(np.diff(edges))) if len(edges) > 1 else 0.0
        features["temp_new_nodes_per_window"] = float(np.mean(np.diff(nodes))) if len(nodes) > 1 else 0.0
        features["temp_component_stability"] = float(1.0 - np.std(components) / max(1, np.mean(components))) if np.mean(components) > 0 else 0.0

        return features

    def _get_feature_names(self) -> List[str]:
        """Get all feature names"""
        base = [
            "num_nodes", "num_edges", "density", "avg_clustering",
            "degree_mean", "degree_std", "degree_max", "degree_min",
            "cent_degree_mean", "cent_degree_max", "cent_between_mean", "cent_between_max",
            "num_components", "largest_component_size", "component_size_ratio"
        ]
        edge_types = [f"edge_{et}_count" for et in self.config.edge_types] + \
                     [f"edge_{et}_ratio" for et in self.config.edge_types]
        tree = ["tree_depth_max", "tree_depth_mean", "tree_branching_max", "tree_branching_mean", "tree_width_max", "unique_parents"]
        net = ["net_unique_ips", "net_unique_ports", "net_external_ratio", "net_unique_protocols", "net_avg_connections_per_process"]
        file = ["file_unique_paths", "file_unique_extensions", "file_temp_ratio", "file_system32_ratio", "file_user_profile_ratio", "file_avg_per_process"]
        temp = ["temp_graph_growth_rate", "temp_edge_burst_max", "temp_new_nodes_per_window", "temp_component_stability"]
        return base + edge_types + tree + net + file + temp


def extract_graph_features(
    df: pd.DataFrame,
    max_nodes: int = 10000,
    edge_types: List[str] = None
) -> pd.DataFrame:
    """Convenience function for graph feature extraction"""
    config = GraphConfig(max_nodes=max_nodes, edge_types=edge_types)
    extractor = GraphFeatureExtractor(config)
    return extractor.fit_transform(df)