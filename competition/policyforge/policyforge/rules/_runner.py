"""Child process for sandbox.run_rule. Reads one JSON payload on stdin, prints one JSON line.

Runs under `python -I -S`. It applies CPU and memory limits, removes every builtin but a short safe list, and
times each case with an interval timer. Rules are already statically validated by the parent.
"""

import builtins
import json
import math
import resource
import signal
import sys

ALLOWED_OUTPUT = (str, int, float, bool)


class CaseTimeout(Exception):
    pass


def _limit_resources(total_cpu_seconds: int) -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (total_cpu_seconds, total_cpu_seconds + 1))
    try:  # Not enforced on macOS; effective on Linux, where training rewards run.
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    except (ValueError, OSError):
        pass


def _on_alarm(signum, frame):
    raise CaseTimeout()


def main() -> None:
    payload = json.loads(sys.stdin.read())
    cases, per_case = payload["cases"], float(payload["per_case_seconds"])
    _limit_resources(int(per_case * len(cases)) + 5)
    safe = {name: getattr(builtins, name) for name in payload["safe_builtins"]}
    namespace = {"__builtins__": safe}
    try:
        exec(compile(payload["source"], "<rule>", "exec"), namespace)
        decide = namespace["decide"]
    except Exception as error:  # noqa: BLE001 - any failure to load the rule is reported, not raised
        print(json.dumps({"error": f"load failed: {type(error).__name__}: {error}"}))
        return
    signal.signal(signal.SIGALRM, _on_alarm)
    trace_lines = bool(payload.get("trace_lines", False))
    outputs, errors = [], []
    line_traces: list[list[int]] = []
    for case in cases:
        executed: set[int] = set()
        if trace_lines:
            def _tracer(frame, event, arg, _executed=executed):
                if frame.f_code.co_filename == "<rule>":
                    if event == "line":
                        _executed.add(frame.f_lineno)
                    return _tracer
                return None

            sys.settrace(_tracer)
        signal.setitimer(signal.ITIMER_REAL, per_case)
        try:
            value = decide(dict(case))
            signal.setitimer(signal.ITIMER_REAL, 0)
            if not isinstance(value, ALLOWED_OUTPUT) or (isinstance(value, float) and not math.isfinite(value)):
                raise TypeError(f"invalid output type {type(value).__name__}")
            outputs.append(value)
            errors.append(None)
        except CaseTimeout:
            outputs.append(None)
            errors.append(f"timeout after {per_case}s")
        except TypeError as error:
            signal.setitimer(signal.ITIMER_REAL, 0)
            outputs.append(None)
            message = str(error)
            errors.append(f"output: {message}" if message.startswith("invalid output") else f"TypeError: {message}")
        except BaseException as error:  # noqa: BLE001 - recursion, memory and key errors are case failures
            signal.setitimer(signal.ITIMER_REAL, 0)
            outputs.append(None)
            errors.append(f"{type(error).__name__}: {error}")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if trace_lines:
                sys.settrace(None)
                line_traces.append(sorted(executed))
    result = {"outputs": outputs, "errors": errors}
    if trace_lines:
        result["line_traces"] = line_traces
    print(json.dumps(result))


if __name__ == "__main__":
    main()
