"""Backward-compatible wrapper delegating to canonical V5 trainer (`training.driving_policy.train_vla_v5`)."""

from training.driving_policy.train_vla_v5 import UE58VLADataset, main, train_vla_v5

train_vla_v2 = train_vla_v5

__all__ = ["UE58VLADataset", "main", "train_vla_v2", "train_vla_v5"]

if __name__ == "__main__":
    main()
