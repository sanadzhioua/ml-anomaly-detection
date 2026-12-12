"""
Sequential Feature Extractor for Sysmon Events

Extracts sequence-based features from event streams:
- n-gram frequencies of event IDs
- Process tree sequences
- Command line token sequences
- Markov chain transition probabilities
- Sequence embeddings (for LSTM-AE)
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
import re


@dataclass
class SequentialConfig:
    ngram_range: Tuple[int, int] = (2, 3)
    max_features: int = 5000
    sequence_length: int = 50
    min_df: int = 2
    max_df: float = 0.95
    use_tfidf: bool = False


class SequentialFeatureExtractor:
    """
    Extract sequential features from Sysmon event streams.

    Features:
    - Event ID n-grams (characterize behavior patterns)
    - Process tree depth/branching sequences
    - Command line token n-grams (detect obfuscation, living-off-the-land)
    - Transition matrices between event types
    - Fixed-length sequences for LSTM input
    """

    def __init__(self, config: Optional[SequentialConfig] = None):
        self.config = config or SequentialConfig()
        self.vectorizer: Optional[CountVectorizer] = None
        self.feature_names: List[str] = []
        self.event_id_vocab: Dict[int, int] = {}
        self.cmd_token_vocab: Dict[str, int] = {}

    def fit(self, df: pd.DataFrame) -> "SequentialFeatureExtractor":
        """Learn vocabularies and vectorizers from data"""
        # Build event ID sequences per user/session
        sequences = self._build_sequences(df)

        # Event ID n-grams
        event_id_docs = [" ".join(map(str, seq)) for seq in sequences]
        self.vectorizer = CountVectorizer(
            ngram_range=self.config.ngram_range,
            max_features=self.config.max_features,
            min_df=self.config.min_df,
            max_df=self.config.max_df,
            analyzer="word",
            token_pattern=r"\d+"
        )
        self.feature_names = []
        try:
            self.vectorizer.fit(event_id_docs)
        except ValueError as exc:
            if not any(message in str(exc).lower() for message in (
                "empty vocabulary", "after pruning", "max_df corresponds to",
            )):
                raise
            self.vectorizer = None
        else:
            self.feature_names = [f"eid_ngram_{name}" for name in self.vectorizer.get_feature_names_out()]

        # Build event ID vocabulary for sequence encoding
        all_eids = set()
        for seq in sequences:
            all_eids.update(seq)
        self.event_id_vocab = {eid: i+2 for i, eid in enumerate(sorted(all_eids))}  # 0 = padding, 1 = unseen

        # Command line token vocabulary
        cmd_tokens = set()
        for _, row in df.iterrows():
            if "command_line" in row and pd.notna(row["command_line"]) and row["command_line"]:
                tokens = self._tokenize_command_line(row["command_line"])
                cmd_tokens.update(tokens)
        self.cmd_token_vocab = {tok: i+1 for i, tok in enumerate(sorted(cmd_tokens))}

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract sequential features"""
        if df.empty:
            return pd.DataFrame()

        sequences = self._build_sequences(df)

        # Event ID n-gram features
        event_id_docs = [" ".join(map(str, seq)) for seq in sequences]
        if self.vectorizer is not None:
            ngram_features = self.vectorizer.transform(event_id_docs).toarray()
        else:
            ngram_features = np.zeros((len(sequences), len(self.feature_names)))

        # Sequence features for LSTM
        lstm_sequences = self._encode_sequences(sequences)

        # Transition matrix features
        trans_features = self._extract_transition_features(sequences)

        # Command line features
        cmd_features = self._extract_command_features(df)

        # Combine
        n_users = len(sequences)
        combined = np.hstack([
            ngram_features,
            trans_features,
            cmd_features
        ]) if n_users > 0 else np.array([]).reshape(0, -1)

        # Feature names
        trans_names = [f"trans_{i}" for i in range(trans_features.shape[1])] if trans_features.size > 0 else []
        cmd_names = [f"cmd_{i}" for i in range(cmd_features.shape[1])] if cmd_features.size > 0 else []
        all_names = self.feature_names + trans_names + cmd_names

        # Get user identifiers
        users = []
        for user, _ in df.groupby("user"):
            users.append(user)

        result_df = pd.DataFrame(combined, columns=all_names)
        result_df.insert(0, "user", users[:len(result_df)])

        # Store LSTM sequences separately (as attribute)
        self.lstm_sequences_ = lstm_sequences

        return result_df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def _build_sequences(self, df: pd.DataFrame) -> List[List[int]]:
        """Build event ID sequences per user"""
        sequences = []
        for _, user_df in df.groupby("user"):
            user_df = user_df.sort_values("timestamp")
            if "event_id" in user_df.columns:
                seq = user_df["event_id"].tolist()
            else:
                seq = [1] * len(user_df)  # fallback
            sequences.append(seq)
        return sequences

    def _encode_sequences(self, sequences: List[List[int]]) -> np.ndarray:
        """Encode sequences to fixed length for LSTM input"""
        max_len = self.config.sequence_length

        encoded = np.zeros((len(sequences), max_len), dtype=np.int32)
        for i, seq in enumerate(sequences):
            # Take last max_len events
            seq = seq[-max_len:]
            for j, eid in enumerate(seq):
                encoded[i, j] = self.event_id_vocab.get(eid, 1)
        return encoded

    def _extract_transition_features(self, sequences: List[List[int]]) -> np.ndarray:
        """Extract Markov transition matrix features"""
        if not self.event_id_vocab:
            return np.zeros((len(sequences), 0))

        n_states = len(self.event_id_vocab) + 2
        features = []

        for seq in sequences:
            if len(seq) < 2:
                features.append(np.zeros(n_states * n_states))
                continue

            # Build transition count matrix
            trans_counts = np.zeros((n_states, n_states))
            for i in range(len(seq) - 1):
                from_state = self.event_id_vocab.get(seq[i], 1)
                to_state = self.event_id_vocab.get(seq[i+1], 1)
                trans_counts[from_state, to_state] += 1

            # Normalize to probabilities
            row_sums = trans_counts.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            trans_probs = trans_counts / row_sums

            # Flatten upper triangle (or full matrix for small vocab)
            features.append(trans_probs.flatten())

        return np.array(features) if features else np.zeros((len(sequences), 0))

    def _tokenize_command_line(self, cmdline: str) -> List[str]:
        """Tokenize command line into meaningful tokens"""
        if not cmdline:
            return []

        # Split on common delimiters
        tokens = re.split(r'[\s\\/=\-:,;|&><"]+', cmdline.lower())
        # Filter: keep tokens with alphanumeric, length 2-50
        tokens = [t for t in tokens if 2 <= len(t) <= 50 and any(c.isalnum() for c in t)]
        return tokens

    def _extract_command_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract command line token frequency features per user"""
        if not self.cmd_token_vocab:
            return np.zeros((df["user"].nunique(), 0))

        user_cmds = df.groupby("user")["command_line"].apply(
            lambda x: " ".join(x.dropna().astype(str))
        ).to_dict()

        n_tokens = len(self.cmd_token_vocab) + 1
        features = np.zeros((len(user_cmds), min(n_tokens, 100)))  # Cap at 100 dims

        for i, (user, cmd_text) in enumerate(user_cmds.items()):
            tokens = self._tokenize_command_line(cmd_text)
            token_counts = Counter(tokens)
            for tok, count in token_counts.items():
                idx = self.cmd_token_vocab.get(tok, 0)
                if 0 < idx < features.shape[1]:
                    features[i, idx-1] = count

        # Log transform
        features = np.log1p(features)
        return features


def extract_sequential_features(
    df: pd.DataFrame,
    ngram_range: Tuple[int, int] = (2, 3),
    max_features: int = 5000,
    sequence_length: int = 50
) -> pd.DataFrame:
    """Convenience function for sequential feature extraction"""
    config = SequentialConfig(
        ngram_range=ngram_range,
        max_features=max_features,
        sequence_length=sequence_length
    )
    extractor = SequentialFeatureExtractor(config)
    return extractor.fit_transform(df)