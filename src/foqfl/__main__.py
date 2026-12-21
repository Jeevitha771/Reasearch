"""Setup checks and result reservations for the CPU benchmark."""

import argparse
from dataclasses import asdict
from importlib import import_module, metadata
import json
from pathlib import Path
import sys

from .config import Method, load_config
from .runs import reserve_run


def doctor() -> None:
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    for package, module in (
        ("foqfl", "foqfl"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("scikit-learn", "sklearn"),
        ("PennyLane", "pennylane"),
        ("cvxpy", "cvxpy"),
        ("clarabel", "clarabel"),
        ("pytest", "pytest"),
        ("PyYAML", "yaml"),
        ("matplotlib", "matplotlib"),
    ):
        import_module(module)
        print(f"{package} {metadata.version(package)}")

    import cvxpy as cp

    print("Installed solvers:", ", ".join(cp.installed_solvers()))
    t = cp.Variable()
    problem = cp.Problem(cp.Minimize(t), [cp.SOC(t, cp.Constant([3.0, 4.0]))])
    value = problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL or not abs(value - 5.0) < 1e-6:
        raise RuntimeError(f"conic check failed: {problem.status}, objective {value}")
    print(f"CLARABEL conic check: {problem.status}, objective {value:.8f}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m foqfl", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="check development imports and solve a small cone problem")
    circuit = commands.add_parser("circuit-check", help="check exact circuit gradients on synthetic angles")
    circuit.add_argument("--seed", type=int, default=11)
    circuit.add_argument("--cases", type=int, default=12)
    circuit.add_argument("--repeats", type=int, default=5)
    circuit.add_argument("--results-dir", type=Path, default=Path("results/circuit"))
    sampling = commands.add_parser("sampling-check", help="verify finite-shot gradient statistics")
    sampling.add_argument("--seed", type=int, default=11)
    sampling.add_argument("--repeats", type=int, default=20000)
    sampling.add_argument("--results-dir", type=Path, default=Path("results/sampling"))
    scheduler = commands.add_parser("scheduler-check", help="verify guarded allocation and rounding")
    scheduler.add_argument("--seed", type=int, default=11)
    scheduler.add_argument("--cases", type=int, default=12)
    scheduler.add_argument("--repeats", type=int, default=5)
    scheduler.add_argument("--results-dir", type=Path, default=Path("results/scheduler"))
    protection = commands.add_parser("protection-check", help="check validation directions and pilot intervals")
    protection.add_argument("--config", type=Path, required=True)
    protection.add_argument("--round-delta", type=float, default=0.05)
    protection.add_argument("--width-repeats", type=int, default=1000)
    protection.add_argument("--results-dir", type=Path, default=Path("results/protection"))
    round_command = commands.add_parser("round", help="run one synchronous federated SGD step per method")
    round_command.add_argument("--config", type=Path, required=True)
    round_command.add_argument("--seed", type=int, required=True)
    round_command.add_argument("--round-index", type=int, default=0)
    round_command.add_argument("--method", choices=["all", *(m.value for m in Method)], default="all")
    round_command.add_argument("--results-dir", type=Path, default=Path("results/rounds"))
    train = commands.add_parser("train-pilot", help="run or resume the WDBC training pilot")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--results-dir", type=Path, default=Path("results/training"))
    train.add_argument("--common-audit", type=Path, help="completed phase 07 fixed-state audit")
    train.add_argument("--smoke", action="store_true", help="run the first seed for two rounds at the configured budget")
    train.add_argument("--stop-after", type=int, help="stop each method at this absolute round count")
    accuracy = commands.add_parser("accuracy-smoke", help="compare DAQFL-inspired weights at shared initialization")
    accuracy.add_argument("--config", type=Path, required=True)
    accuracy.add_argument("--seed", type=int, required=True)
    accuracy.add_argument("--results-dir", type=Path, default=Path("results/accuracy-smoke"))
    controls = commands.add_parser("controls-smoke", help="pair logistic FedAvg and quantum controls for two rounds")
    controls.add_argument("--config", type=Path, required=True)
    controls.add_argument("--seed", type=int, required=True)
    controls.add_argument("--results-dir", type=Path, default=Path("results/controls-smoke"))
    gamma = commands.add_parser("gamma-audit", help="compare Gamma and box guards at frozen states")
    gamma.add_argument("--config", type=Path, required=True)
    gamma.add_argument("--results-dir", type=Path, default=Path("results/gamma-audit"))
    stress = commands.add_parser("stress", help="run or preflight the noisy WDBC development sweep")
    stress.add_argument("--config", type=Path, required=True)
    stress.add_argument("--suite", choices=("plan", "smoke", "sweep"), default="smoke")
    stress.add_argument("--case", action="append", help="select a named one-factor case, repeat for more")
    stress.add_argument("--seed", type=int, action="append", help="select a configured seed, repeat for more")
    stress.add_argument("--rounds", type=int, default=6)
    stress.add_argument("--results-dir", type=Path, default=Path("results/stress"))
    ctg = commands.add_parser("ctg-smoke", help="run one paired independent-readout CTG round")
    ctg_source = ctg.add_mutually_exclusive_group(required=True)
    ctg_source.add_argument("--synthetic", action="store_true", help="use the checked synthetic CSV fixture")
    ctg_source.add_argument("--csv", type=Path, help="use a local CTG CSV with original feature names")
    ctg.add_argument("--group-column", help="use a specific patient or exam grouping column")
    ctg.add_argument("--seed", type=int, default=11)
    ctg.add_argument("--shots", type=int, default=2000)
    ctg.add_argument("--results-dir", type=Path, default=Path("results/ctg-smoke"))
    evaluation = commands.add_parser("evaluate-panel", help="freeze or run the primary WDBC holdout panel")
    evaluation_commands = evaluation.add_subparsers(dest="evaluation_action", required=True)
    freeze = evaluation_commands.add_parser("freeze", help="check resources and freeze the protocol")
    freeze.add_argument("--config", type=Path, required=True)
    freeze.add_argument("--results-dir", type=Path, default=Path("results/evaluation"))
    run_panel = evaluation_commands.add_parser("run", help="resume one named shard")
    run_panel.add_argument("--panel", type=Path, required=True)
    run_panel.add_argument("--shard", choices=("primary",), required=True)
    run_panel.add_argument("--max-new-rounds", type=int)
    run_panel.add_argument("--train-only", action="store_true")
    panel_status = evaluation_commands.add_parser("status", help="verify shard progress or completed artifacts")
    panel_status.add_argument("--panel", type=Path, required=True)
    validate = commands.add_parser("validate-config", help="show planned per-round costs")
    reserve = commands.add_parser("reserve", help="create a new manifest without running training")
    data = commands.add_parser("data", help="prepare WDBC splits and training hospital assignments")
    data.add_argument("--seed", type=int, help="one configured seed (default: all)")
    data.add_argument("--min-site-size", type=int, default=10)
    data.add_argument("--max-attempts", type=int, default=1000)
    data.add_argument("--results-dir", type=Path, default=Path("results/data"))
    for command in (validate, reserve, data):
        command.add_argument("--config", type=Path, required=True)
    reserve.add_argument("--method", choices=[method.value for method in Method], required=True)
    reserve.add_argument("--seed", type=int, required=True)
    reserve.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.command == "doctor":
        doctor()
        return
    try:
        if args.command == "scheduler-check":
            from .scheduler_checks import save_scheduler_report

            save_scheduler_report(args.results_dir, args.seed, args.cases, args.repeats)
            return
        if args.command == "sampling-check":
            from .sampling_checks import save_sampling_report

            save_sampling_report(args.results_dir, args.seed, args.repeats)
            return
        if args.command == "circuit-check":
            from .quantum_checks import save_circuit_report

            save_circuit_report(args.results_dir, args.seed, args.cases, args.repeats)
            return
        if args.command == "ctg-smoke":
            from .ctg import save_ctg_smoke

            output = save_ctg_smoke(args.results_dir, seed=args.seed, total=args.shots,
                                    csv_path=args.csv, group_column=args.group_column)
            print(f"Verified paired three-output CTG smoke -> {output}")
            return
        if args.command == "evaluate-panel":
            from .evaluation import run_panel, status_panel
            from .evaluation_protocol import freeze_panel

            if args.evaluation_action == "freeze":
                output = freeze_panel(args.config, args.results_dir)
                print(f"Frozen paired protocol -> {output}")
            else:
                result = (status_panel(args.panel) if args.evaluation_action == "status"
                          else run_panel(args.panel, shard_name=args.shard, max_new_rounds=args.max_new_rounds,
                                         train_only=args.train_only))
                print(json.dumps(result, indent=2))
            return
        config = load_config(args.config)
        if args.command == "protection-check":
            from .protection_checks import save_protection_report

            save_protection_report(config, args.results_dir, round_delta=args.round_delta,
                                   width_repeats=args.width_repeats)
        elif args.command == "round":
            from .round_artifacts import save_rounds

            save_rounds(config, args.results_dir, args.seed, method=args.method, round_index=args.round_index)
        elif args.command == "train-pilot":
            from dataclasses import replace
            from .pilot_audit import summarize_common_audit
            from .training import train_pilot

            if args.smoke:
                config = replace(config, seeds=config.seeds[:1], rounds=2)
            audit = None if args.common_audit is None else summarize_common_audit(args.common_audit, config)
            path, report = train_pilot(config, args.results_dir, stop_after=args.stop_after, common_audit=audit)
            print(f"Training {report['status']}, {report['total_training_shots']} measured shots -> {path}")
        elif args.command == "accuracy-smoke":
            from .accuracy_controls import save_accuracy_smoke

            output = save_accuracy_smoke(config, args.results_dir, args.seed)
            print(f"Verified three paired rounds and matched-step equivalence -> {output}")
        elif args.command == "controls-smoke":
            from .controls import save_controls_smoke

            output = save_controls_smoke(config, args.results_dir, args.seed)
            print(f"Verified two paired communication rounds -> {output}")
        elif args.command == "gamma-audit":
            from .gamma_audit import save_gamma_audit

            output = save_gamma_audit(config, args.results_dir)
            print(f"Verified the frozen-state Gamma audit -> {output}")
        elif args.command == "stress":
            from .stress import SCENARIOS, SMOKE_CASES, plan_sweep, save_stress

            cases = args.case or (SMOKE_CASES if args.suite == "smoke" else tuple(SCENARIOS))
            seeds = args.seed or config.seeds[:1 if args.suite == "smoke" else 2]
            if args.suite == "plan":
                print(json.dumps(plan_sweep(config, cases, seeds, args.rounds), indent=2))
            else:
                output = save_stress(config, args.results_dir, cases, seeds, args.rounds, args.suite)
                print(f"Completed {args.suite} -> {output}")
        elif args.command == "validate-config":
            print(json.dumps({
                "config": asdict(config),
                "planned_per_round": {m.value: asdict(config.budget(m)) for m in Method},
            }, indent=2))
        elif args.command == "data":
            from .data_artifacts import prepare_artifacts

            prepare_artifacts(config, args.results_dir, seed=args.seed,
                              min_site_size=args.min_site_size, max_attempts=args.max_attempts)
        else:
            print(reserve_run(args.results_dir, config, Method(args.method), args.seed))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
