from pathlib import Path
import yaml


REQUIRED_KEYS = {
    "seq_length",
    "per_device_batch_size",
    "optim",
    "learning_rate",
    "weight_decay",
    "logging_steps",
    "adam_beta1",
    "adam_beta2",
    "num_train_epochs",
    "eval_steps",
    "save_steps",
    "gradient_checkpointing",
    "gradient_accumulation_steps",
}


def test_public_training_configs_are_complete():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    for path in config_dir.glob("*.yaml"):
        config = yaml.safe_load(path.read_text())
        assert not REQUIRED_KEYS.difference(config), path
        assert "warmup_steps" in config or "warmup_ratio" in config, path
        assert config["seq_length"] > 0, path
        assert config["per_device_batch_size"] > 0, path
