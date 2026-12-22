"""Validation shared by the formal v1 trajectory entry points."""
import hashlib

def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_params(params):
    require(params["status"] == "frozen", "Parameters are not frozen")
    require(params["experiment_kind"] == "formal", "Not a formal cohort")
    require(params["training_git_commit"] == "be1db551e01d3e2f3be484f5676047366ba68151",
            "Unexpected training commit")
    require(params["expected_runs"] == 30 and params["expected_checkpoints"] == 60,
            "Unexpected cohort size")
    require(params["training_steps"] == 6000 and params["log_interval"] == 100,
            "Unexpected training schedule")
    require(params["models"] == ["mlp", "rff", "rff_chebyshev", "cafe", "cafe_plus"],
            "Unexpected models")
    require(params["data_ids"] == ["signal_low_3hz_v1", "signal_mix_3_15_40hz_v1"],
            "Unexpected signals")
    require(params["seeds"] == [42, 43, 44], "Unexpected seeds")
    for name, value in {
        "phase_min_relative_amplitude": 1e-6, "mse_rtol": 1e-6,
        "mse_atol": 1e-12, "numeric_atol": 1e-12,
        "relative_energy_tol": 1e-12, "convergence_relative_error": 0.01,
    }.items():
        require(params[name] == value, f"Changed frozen parameter: {name}")


def cohort_identity(rows, params):
    expected = {(d, m, s) for d in params["data_ids"]
                for m in params["models"] for s in params["seeds"]}
    actual = [(r["data_id"], r["model"], int(r["seed"])) for r in rows]
    require(len(actual) == 30 and set(actual) == expected,
            "Missing/duplicate cohort identity")
    require(len({r["job_id"] for r in rows}) == 30, "Duplicate job ID")
    require(len({r["run_id"] for r in rows}) == 30, "Duplicate run ID")
    for r in rows:
        require(r["kind"] == "formal" and r["status"] == "completed"
                and r["actual_commit"] == params["training_git_commit"]
                and int(r["completed_steps"]) == params["training_steps"],
                "Invalid run provenance")
