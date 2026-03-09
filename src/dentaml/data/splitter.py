"""Stratified train/test splitting."""

import pandas as pd
from sklearn.model_selection import train_test_split

from dentaml.config.constants import RANDOM_STATE, TEST_SIZE


def stratified_split(
    df: pd.DataFrame,
    target_col: str = "target",
    test_size: float = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data with stratification on the target column."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=df[target_col],
    )
    return train_df, test_df
