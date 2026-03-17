import cProfile
import pstats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cellgen.problems import initialize_cantilever_problem as _initialize_cantilever_problem
import cantilever_top


def test_cantilever_solve_hot_function(monkeypatch, tmp_path):
    def _tiny_problem(*_, **__):
        return _initialize_cantilever_problem(L=0.2, H=0.1, elx=6, ely=3, hole_x=2, hole_y=2)

    monkeypatch.setattr(cantilever_top, "initialize_cantilever_problem", _tiny_problem)

    profiler = cProfile.Profile()

    problem = cantilever_top.BeamProblem(vol_frac=0.4)
    profiler.runcall(problem.solve, max_iteration=2, filename=str(tmp_path / "simp_with_holes.xdmf"))

    stats = pstats.Stats(profiler)
    filtered = []
    for (filename, _, func_name), stat in stats.stats.items():
        _, ncalls, _, cumtime, _ = stat
        if ncalls <= 1:
            continue
        if "cellgen" not in filename:
            continue
        filtered.append({"name": func_name, "filename": filename, "ncalls": ncalls, "cumtime": cumtime})

    assert filtered, "Profiling did not capture any repeated functions from the solving loop."
    filtered.sort(key=lambda entry: entry["cumtime"], reverse=True)
    top = filtered[0]

    print(
        f"Top repeated function: {top['name']} "
        f"({top['cumtime']:.4f}s over {top['ncalls']} calls) "
        f"from {top['filename']}"
    )


if __name__ == "__main__":
    from unittest.mock import patch
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        def _tiny_problem(*_, **__):
            return _initialize_cantilever_problem(L=0.2, H=0.1, elx=6, ely=3, hole_x=2, hole_y=2)

        with patch.object(cantilever_top, "initialize_cantilever_problem", _tiny_problem):
            profiler = cProfile.Profile()

            problem = cantilever_top.BeamProblem(vol_frac=0.4)
            profiler.runcall(problem.solve, max_iteration=2, filename=str(Path(tmp_dir) / "simp_with_holes.xdmf"))

            stats = pstats.Stats(profiler)
            filtered = []
            for (filename, _, func_name), stat in stats.stats.items():
                _, ncalls, _, cumtime, _ = stat
                if ncalls <= 1:
                    continue
                if "cellgen" not in filename:
                    continue
                filtered.append({"name": func_name, "filename": filename, "ncalls": ncalls, "cumtime": cumtime})

            if not filtered:
                print("WARNING: Profiling did not capture any repeated functions from the solving loop.")
            else:
                filtered.sort(key=lambda entry: entry["cumtime"], reverse=True)
                top = filtered[0]

                print(
                    f"Top repeated function: {top['name']} "
                    f"({top['cumtime']:.4f}s over {top['ncalls']} calls) "
                    f"from {top['filename']}"
                )
