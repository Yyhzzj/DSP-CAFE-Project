"""Versioned, short pilot inputs. These IDs are separate from E5 replay and smoke."""

IMAGE_ID = "p1_upstream04"
IMAGE_PATH = "third_party/CAFE/data/04.png"


def validate_pilot(cfg: dict) -> None:
    data = cfg["data"]
    if cfg["training"]["num_steps"] > 500:
        raise ValueError("Pilot budget is limited to 500 updates")
    if not cfg["output"]["save_checkpoint"] or not cfg["evaluation"].get("frequency"):
        raise ValueError("Pilots require checkpoints and frequency metrics")
    if cfg["experiment"]["task_type"] == "signal":
        if (data["data_id"] not in ("p1_low", "p1_mix") or data["n"] != 1024
                or data["sample_rate_hz"] != 1024):
            raise ValueError("Expected a pilot signal plan at 1024 samples / 1024 Hz")
    elif (data["data_id"] != IMAGE_ID or data["data_path"] != IMAGE_PATH
          or data["grid_shape"] not in ([256, 256], [512, 512])
          or not data["normalize"] or not cfg["output"]["save_images"]):
        raise ValueError("Expected the registered pilot RGB image and output settings")
