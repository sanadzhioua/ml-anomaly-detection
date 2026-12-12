"""
Error Analysis for Anomaly Detection

Detailed analysis of false positives and false negatives.
MITRE ATT&CK mapping, feature importance, pattern discovery.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from collections import Counter


@dataclass
class ErrorAnalysisResult:
    """Container for error analysis results"""
    false_positives: pd.DataFrame
    false_negatives: pd.DataFrame
    fp_summary: Dict[str, Any]
    fn_summary: Dict[str, Any]
    mitre_mapping: Dict[str, int]
    feature_importance: Dict[str, float]
    recommendations: List[str]


class ErrorAnalyzer:
    """
    Analyze model errors (FP/FN) for anomaly detection.

    Features:
    - False positive/negative breakdown by event type, user, time
    - MITRE ATT&CK technique mapping
    - Feature contribution analysis
    - Pattern discovery in errors
    - Actionable recommendations
    """

    def __init__(self, mitre_mapping: Optional[Dict[str, str]] = None):
        """
        Args:
            mitre_mapping: Dict mapping event patterns to MITRE technique IDs
        """
        self.mitre_mapping = mitre_mapping or self._default_mitre_mapping()

    def _default_mitre_mapping(self) -> Dict[str, str]:
        """Default MITRE ATT&CK technique mappings for Sysmon events"""
        return {
            "powershell_encoded": "T1059.001",
            "powershell_download": "T1059.001",
            "cmd_powershell": "T1059.003",
            "certutil_download": "T1105",
            "rundll32_execution": "T1218.011",
            "wscript_execution": "T1059.005",
            "lsass_access": "T1003",
            "process_injection": "T1055",
            "credential_dumping": "T1003",
            "network_c2": "T1071",
            "dns_tunneling": "T1071.004",
        }

    def analyze(
        self,
        df: pd.DataFrame,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_scores: np.ndarray,
        top_k: int = 50
    ) -> ErrorAnalysisResult:
        """
        Perform comprehensive error analysis.

        Args:
            df: Original dataframe with features and metadata
            y_true: Ground truth (1=normal, 0=anomaly)
            y_pred: Predictions (1=normal, 0=anomaly)
            y_scores: Anomaly scores (higher = more anomalous)
            top_k: Number of top errors to analyze

        Returns:
            ErrorAnalysisResult with detailed analysis
        """
        # Identify errors
        fp_mask = (y_true == 1) & (y_pred == 0)  # Benign flagged as attack
        fn_mask = (y_true == 0) & (y_pred == 1)  # Attack missed

        fp_df = df[fp_mask].copy()
        fn_df = df[fn_mask].copy()

        # Add scores
        fp_df["anomaly_score"] = y_scores[fp_mask]
        fn_df["anomaly_score"] = y_scores[fn_mask]

        # Sort by score severity
        fp_df = fp_df.sort_values("anomaly_score", ascending=False).head(top_k)
        fn_df = fn_df.sort_values("anomaly_score", ascending=True).head(top_k)

        # Summaries
        fp_summary = self._summarize_errors(fp_df, "false_positive")
        fn_summary = self._summarize_errors(fn_df, "false_negative")

        # MITRE mapping
        mitre_counts = self._map_mitre_techniques(fn_df)

        # Feature importance (for FP: which features drive false alarms)
        fp_feature_importance = self._analyze_feature_importance(fp_df, df)

        # Recommendations
        recommendations = self._generate_recommendations(fp_summary, fn_summary, mitre_counts)

        return ErrorAnalysisResult(
            false_positives=fp_df,
            false_negatives=fn_df,
            fp_summary=fp_summary,
            fn_summary=fn_summary,
            mitre_mapping=mitre_counts,
            feature_importance=fp_feature_importance,
            recommendations=recommendations
        )

    def _summarize_errors(self, error_df: pd.DataFrame, error_type: str) -> Dict[str, Any]:
        """Generate summary statistics for errors"""
        if error_df.empty:
            return {
                "count": 0,
                "by_event_id": {},
                "by_user": {},
                "by_hour": {},
                "top_processes": {},
                "top_commands": {},
                "avg_score": 0.0,
            }

        summary = {
            "count": len(error_df),
            "by_event_id": error_df["event_id"].value_counts().to_dict() if "event_id" in error_df else {},
            "by_user": error_df["user"].value_counts().head(10).to_dict() if "user" in error_df else {},
            "by_hour": error_df["timestamp"].dt.hour.value_counts().sort_index().to_dict()
                       if "timestamp" in error_df else {},
            "top_processes": error_df["image"].value_counts().head(10).to_dict()
                           if "image" in error_df else {},
            "avg_score": float(error_df["anomaly_score"].mean()) if "anomaly_score" in error_df else 0.0,
        }

        # Command line analysis for false positives
        if "command_line" in error_df and error_type == "false_positive":
            cmd_patterns = self._extract_command_patterns(error_df["command_line"].dropna())
            summary["top_commands"] = dict(Counter(cmd_patterns).most_common(10))

        return summary

    def _extract_command_patterns(self, commands: pd.Series) -> List[str]:
        """Extract suspicious command patterns"""
        patterns = []
        for cmd in commands:
            cmd_lower = cmd.lower()
            if "encoded" in cmd_lower or "-enc" in cmd_lower:
                patterns.append("powershell_encoded")
            elif "downloadstring" in cmd_lower or "webclient" in cmd_lower:
                patterns.append("powershell_download")
            elif "powershell" in cmd_lower and "cmd" in cmd_lower:
                patterns.append("cmd_powershell")
            elif "certutil" in cmd_lower and ("-urlcache" in cmd_lower or "-decode" in cmd_lower):
                patterns.append("certutil_download")
            elif "rundll32" in cmd_lower:
                patterns.append("rundll32_execution")
            elif "wscript" in cmd_lower or "cscript" in cmd_lower:
                patterns.append("wscript_execution")
            else:
                patterns.append("other")
        return patterns

    def _map_mitre_techniques(self, fn_df: pd.DataFrame) -> Dict[str, int]:
        """Map false negatives to MITRE ATT&CK techniques"""
        mitre_counts = Counter()

        for _, row in fn_df.iterrows():
            # Check command line
            if "command_line" in row and pd.notna(row["command_line"]):
                cmd = row["command_line"].lower()
                for pattern, technique in self.mitre_mapping.items():
                    if pattern.replace("_", " ") in cmd:
                        mitre_counts[technique] += 1
                        break

            # Check event ID patterns
            eid = row.get("event_id", 0)
            if eid == 10:  # Process Access
                mitre_counts["T1003"] += 1  # Credential Access
            elif eid == 8:  # CreateRemoteThread
                mitre_counts["T1055"] += 1  # Process Injection
            elif eid == 3:  # Network Connect
                dest_ip = row.get("destination_ip", "")
                if dest_ip and not self._is_internal_ip(dest_ip):
                    mitre_counts["T1071"] += 1  # Application Layer Protocol
            elif eid == 22:  # DNS Query
                query = row.get("query_name", "")
                if any(susp in query for susp in [".tk", ".ml", ".ga", ".cf", "c2", "beacon"]):
                    mitre_counts["T1071.004"] += 1  # DNS

        return dict(mitre_counts)

    def _is_internal_ip(self, ip: str) -> bool:
        """Check if IP is internal"""
        try:
            parts = list(map(int, ip.split(".")))
            return (parts[0] == 10) or \
                   (parts[0] == 172 and 16 <= parts[1] <= 31) or \
                   (parts[0] == 192 and parts[1] == 168) or \
                   (parts[0] == 127)
        except (AttributeError, IndexError, ValueError):
            return True

    def _analyze_feature_importance(
        self,
        fp_df: pd.DataFrame,
        full_df: pd.DataFrame
    ) -> Dict[str, float]:
        """Analyze which features contribute most to false positives"""
        if fp_df.empty:
            return {}

        # Compare feature distributions between FP and true negatives
        tn_mask = (full_df["label"] == "benign") if "label" in full_df else np.ones(len(full_df), dtype=bool)
        tn_df = full_df[tn_mask]

        numeric_cols = fp_df.select_dtypes(include=[np.number]).columns
        importance = {}

        for col in numeric_cols:
            if col in tn_df.columns and col != "anomaly_score":
                fp_vals = fp_df[col].dropna()
                tn_vals = tn_df[col].dropna()
                if len(fp_vals) > 0 and len(tn_vals) > 0:
                    # Cohen's d effect size
                    d = (fp_vals.mean() - tn_vals.mean()) / np.sqrt(
                        (fp_vals.var() + tn_vals.var()) / 2 + 1e-10
                    )
                    importance[col] = float(abs(d))

        # Sort by importance
        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:20])

    def _generate_recommendations(
        self,
        fp_summary: Dict,
        fn_summary: Dict,
        mitre_counts: Dict
    ) -> List[str]:
        """Generate actionable recommendations from error analysis"""
        recs = []

        # FP recommendations
        if fp_summary["count"] > 0:
            top_user = max(fp_summary["by_user"].items(), key=lambda x: x[1])[0] if fp_summary["by_user"] else None
            if top_user:
                recs.append(f"High FP rate for user '{top_user}' - consider user-specific baseline or whitelisting")

            top_process = max(fp_summary["top_processes"].items(), key=lambda x: x[1])[0] if fp_summary["top_processes"] else None
            if top_process and "powershell" in top_process.lower():
                recs.append("PowerShell generating FPs - tune feature weights for encoded commands or add allowlist for admin scripts")

            if "powershell_encoded" in fp_summary.get("top_commands", {}):
                recs.append("Encoded PowerShell commands causing FPs - verify if legitimate admin activity, adjust threshold")

        # FN recommendations
        if fn_summary["count"] > 0:
            if mitre_counts:
                top_mitre = max(mitre_counts.items(), key=lambda x: x[1])[0]
                recs.append(f"Missed {top_mitre} attacks - add specific detection rules or increase sensitivity for this technique")

            if fn_summary["by_event_id"].get(10, 0) > 0:
                recs.append("Process Access (Event 10) to LSASS missed - ensure credential access detection is enabled")

            if fn_summary["by_event_id"].get(3, 0) > 0:
                recs.append("External network connections missed - review network feature weights and DNS anomaly detection")

        # General
        if not recs:
            recs.append("Error rates within acceptable range - monitor for distribution shifts")

        return recs


def analyze_errors(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray,
    top_k: int = 50,
    mitre_mapping: Optional[Dict[str, str]] = None
) -> ErrorAnalysisResult:
    """Convenience function for error analysis"""
    analyzer = ErrorAnalyzer(mitre_mapping)
    return analyzer.analyze(df, y_true, y_pred, y_scores, top_k)