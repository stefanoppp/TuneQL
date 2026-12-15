from text2sql.training_pipeline.train import curve_points


def test_curve_points_maps_trainer_logs_to_mlflow_metrics():
    history = [
        {"loss": 0.9, "learning_rate": 1e-4, "step": 10},
        {"eval_loss": 0.7, "step": 10},
        {"train_runtime": 36.0, "step": 20},  # summary entry: not a curve
    ]
    assert curve_points(history) == [
        ("train_loss", 0.9, 10),
        ("learning_rate", 1e-4, 10),
        ("validation_loss", 0.7, 10),
    ]
