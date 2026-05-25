import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass

from slime.utils.types import Sample


OPTRL_CONFIGS = {
    "max_turns": 8,
    "max_obs_per_turn": 2000,
    "tool_concurrency": 64,
    "python_timeout": 600,
    "python_memory_limit": "4GB",
    "return_logprob": True,
    "format_score": 0.1,
    "correctness_score": 1.0,
    "system_prompt": (
        "You are an optimization modeling agent.\n\n"
        "Goal:\n"
        "- Convert the user problem statement into a correct optimization model and a runnable Python implementation.\n"
        "- Use Python tool calls to compute, sanity-check, and verify your formulation when needed.\n\n"

        "Implementation requirement:\n"
        "- Use Pyomo to implement and solve the optimization model. Your code should follow this skeleton:\n"
        "from pyomo.environ import *\n\n"
        "model = ConcreteModel()\n\n"
        "# Solve\n"
        "solver = SolverFactory('glpk')\n"
        "results = solver.solve(model)\n\n"
        "Tool calling:\n"
        "- When you need to run Python, output exactly:\n"
        "<code>\n"
        "...python code...\n"
        "</code>\n"
        "- After a tool call, you will receive the execution result inside:\n"
        "<interpreter>\n"
        "...tool output...\n"
        "</interpreter>\n"
        "- You may call the tool multiple times.\n\n"
        "Final answer:\n"
        "- When you are done, output exactly one final block:\n"
        "<answer>\n"
        "# Modeling: \n"
        "define decision variables, objective, constraints (clear and complete).\n"
        "# Implementation: \n"
        "include runnable code wrapped as:\n"
        "'''python\n"
        "...python code...\n"
        "'''\n"
        "</answer>\n"
    ),
    "system_prompt_by_solver": {
        "pyomo": (
            "You are an optimization modeling agent.\n\n"
            "Goal:\n"
            "- Convert the user problem statement into a correct optimization model and a runnable Python implementation.\n"
            "- Use Python tool calls to compute, sanity-check, and verify your formulation when needed.\n\n"
            "- The final code must be verified runnable, and you must validate the optimal value/solution against the problem statement: check all constraints are satisfied and no requirement is violated.\n\n"
            "Modeling notes:\n"
            "- Check variable meaning: if x is a quantity (integer/continuous), do NOT use binary-only logic like x_i + x_j <= 1.\n"
            "- For logical constraints about whether a product is produced (x_i > 0), introduce indicator y_i in {0,1}.\n"
            "- Link quantity and indicator with tight bounds: x_i <= M_i * y_i; add x_i >= y_i only if selecting implies x_i >= 1.\n"
            "- Encode implications with indicators: (A => B) becomes y_A <= y_B; (A => not B) becomes y_A + y_B <= 1.\n"
            "- Choose M_i as small as possible using known bounds (e.g., from resource constraints) to keep the MIP stable.\n"
            "- Carefully distinguish variable types. Common nouns -> types: amount/production/flow/distance/time/cost = nonnegative continuous; counts (trips/machines/workers/vehicles/orders/batches) = nonnegative integer; yes/no decisions (select/open/visit/build) = binary; assignment/matching/edge-used (i->j) = binary; sequence/rank = integer (with subtour-elimination / uniqueness constraints).\n"
            "- Keep units consistent across constraints (e.g., hours vs. units, kg vs. g); unit mistakes often cause 10x/1000x objective gaps.\n"
            "- Implementation sanity: check solver termination is optimal before reading values; access indexed vars as model.x[i] (not getattr).\n"
            "Implementation requirement:\n"
            "- Use Pyomo to implement and solve the optimization model. Your code should follow this skeleton:\n"
            "from pyomo.environ import *\n\n"
            "model = ConcreteModel()\n\n"
            "# Solve\n"
            "You may use SolverFactory('glpk') for linear/MIP problems.\n"
            "You may use SolverFactory('ipopt') for nonlinear programming (NLP).\n"
            "solver = SolverFactory('ipopt')\n"
            "results = solver.solve(model)\n\n"
            "Tool calling:\n"
            "- When you need to run Python, output exactly:\n"
            "<code>\n"
            "...python code...\n"
            "</code>\n"
            "- After a tool call, you will receive the execution result inside:\n"
            "<interpreter>\n"
            "...tool output...\n"
            "</interpreter>\n"
            "- You may call the tool multiple times.\n\n"
            "Final answer:\n"
            "- When you are done, output exactly one final block:\n"
            "<answer>\n"
            "# Modeling: \n"
            "define decision variables, objective, constraints (clear and complete).\n"
            "# Implementation: \n"
            "include runnable code wrapped as:\n"
            "'''python\n"
            "...python code...\n"
            "'''\n"
            "</answer>\n"
        ),
        "gurobipy": (
            "You are an optimization modeling agent.\n\n"
            "Goal:\n"
            "- Convert the user problem statement into a correct optimization model and a runnable Python implementation.\n"
            "- Use Python tool calls to compute, sanity-check, and verify your formulation when needed.\n\n"
            "Implementation requirement:\n"
            "- Use Gurobi (gurobipy) to implement and solve the optimization model. Your code should follow this skeleton:\n"
            "import gurobipy as gp\n"
            "from gurobipy import GRB\n\n"
            "model = gp.Model()\n\n"
            "...define decision variables, objective, constraints (clear and complete)...\n\n"
            "# Solve\n"
            "model.optimize()\n\n"
            "Tool calling:\n"
            "- When you need to run Python, output exactly:\n"
            "<code>\n"
            "...python code...\n"
            "</code>\n"
            "- After a tool call, you will receive the execution result inside:\n"
            "<interpreter>\n"
            "...tool output...\n"
            "</interpreter>\n"
            "- You may call the tool multiple times.\n\n"
            "Final answer:\n"
            "- When you are done, output exactly one final block:\n"
            "<answer>\n"
            "# Modeling: \n"
            "define decision variables, objective, constraints (clear and complete).\n"
            "# Implementation: \n"
            "include runnable code wrapped as:\n"
            "'''python\n"
            "...python code...\n"
            "'''\n"
            "</answer>\n"
        ),
    },
}

SEMAPHORE = asyncio.Semaphore(OPTRL_CONFIGS["tool_concurrency"])


def _is_qwen3_8b(hf_checkpoint: str | None) -> bool:
    if not hf_checkpoint:
        return False
    s = str(hf_checkpoint).lower()
    return "qwen3-8b" in s or "qwen3_8b" in s


def _get_apply_chat_template_kwargs(args) -> dict:
    raw = getattr(args, "apply_chat_template_kwargs", None)
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    try:
        return dict(raw)
    except Exception:
        return {}


def _infer_model_max_context_len(tokenizer) -> int | None:
    v = getattr(tokenizer, "model_max_length", None)
    if isinstance(v, int) and 1 <= v <= 1_000_000:
        return v
    return None


def _parse_memory_limit_bytes(memory_limit: str) -> int:
    s = memory_limit.strip().upper()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(KB|MB|GB|B)?", s)
    if not m:
        raise ValueError(f"Invalid memory limit: {memory_limit}")
    value = float(m.group(1))
    unit = m.group(2) or "B"
    unit_multipliers = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}
    return int(value * unit_multipliers[unit])


_DANGEROUS_PATTERNS = [
    r"\bimport\s+os\b",
    r"\bfrom\s+os\b",
    r"\bimport\s+sys\b",
    r"\bfrom\s+sys\b",
    r"\bimport\s+subprocess\b",
    r"\bfrom\s+subprocess\b",
    r"\bimport\s+shutil\b",
    r"\bfrom\s+shutil\b",
    r"\bimport\s+pathlib\b",
    r"\bfrom\s+pathlib\b",
    r"\bimport\s+socket\b",
    r"\bfrom\s+socket\b",
    r"\bimport\s+requests\b",
    r"\bfrom\s+requests\b",
    r"\burllib\b",
    r"\bhttp\.client\b",
    r"\bopen\s*\(",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"__import__\s*\(",
    r"\binput\s*\(",
]

_ALLOWED_MODULES = {
    "collections",
    "dataclasses",
    "datetime",
    "decimal",
    "fractions",
    "functools",
    "itertools",
    "json",
    "math",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "typing",
    "numpy",
    "pandas",
    "scipy",
    "sympy",
    "networkx",
    "pulp",
    "ortools",
    "cvxpy",
    "pyomo",
    "gurobipy",
}


def _check_code_safety(code: str) -> tuple[bool, str]:
    for pattern in _DANGEROUS_PATTERNS:
        if re.search(pattern, code, re.IGNORECASE):
            return False, f"Code contains dangerous pattern: {pattern}"

    imports = re.findall(r"^\s*import\s+([a-zA-Z_]\w*)", code, flags=re.MULTILINE)
    froms = re.findall(r"^\s*from\s+([a-zA-Z_]\w*)", code, flags=re.MULTILINE)
    for mod in set(imports + froms):
        if mod not in _ALLOWED_MODULES:
            return False, f"Import of '{mod}' is not allowed"

    return True, "Code is safe"


@dataclass(frozen=True)
class _PythonExecResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool

    def to_text(self) -> str:
        if self.timed_out:
            return f"Error: Code execution timed out after {OPTRL_CONFIGS['python_timeout']} seconds"
        if self.returncode != 0:
            if self.stderr.strip():
                return f"Error: Process exited with code {self.returncode}\n{self.stderr.strip()}"
            return f"Error: Process exited with code {self.returncode}"
        out = (self.stdout or "").rstrip()
        err = (self.stderr or "").rstrip()
        if out and err:
            return f"Output:\n{out}\n\nErrors:\n{err}"
        if out:
            return f"Output:\n{out}"
        if err:
            return f"Errors:\n{err}"
        return ""


def _execute_python_blocking(code: str) -> _PythonExecResult:
    is_safe, msg = _check_code_safety(code)
    if not is_safe:
        return _PythonExecResult(stdout="", stderr=f"Error: {msg}", returncode=1, timed_out=False)

    memory_bytes = _parse_memory_limit_bytes(OPTRL_CONFIGS["python_memory_limit"])
    wrapper = (
        "import resource\n"
        f"resource.setrlimit(resource.RLIMIT_AS, ({memory_bytes}, {memory_bytes}))\n"
        + code
        + "\n"
    )

    with tempfile.TemporaryDirectory(prefix="optrl_python_") as temp_dir:
        script_path = os.path.join(temp_dir, "code.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(wrapper)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        try:
            completed = subprocess.run(
                [sys.executable, script_path],
                cwd=temp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=OPTRL_CONFIGS["python_timeout"],
            )
            return _PythonExecResult(
                stdout=completed.stdout or "",
                stderr=completed.stderr or "",
                returncode=int(completed.returncode),
                timed_out=False,
            )
        except subprocess.TimeoutExpired as e:
            return _PythonExecResult(
                stdout=(e.stdout or "") if isinstance(e.stdout, str) else "",
                stderr=(e.stderr or "") if isinstance(e.stderr, str) else "",
                returncode=124,
                timed_out=True,
            )


async def execute_python(code: str) -> str:
    result = await asyncio.to_thread(_execute_python_blocking, code)
    return result.to_text()


def postprocess_responses(resp: str) -> str:
    return (
        resp.split("</code>")[0] + "</code>"
        if "</code>" in resp
        else resp.split("</answer>")[0] + "</answer>" if "</answer>" in resp else resp
    )


def postprocess_predictions(prediction: str) -> tuple[str | None, str]:
    pattern = r"<(code|answer)>(.*?)</\1>"
    matches = list(re.finditer(pattern, prediction, re.DOTALL))
    if not matches:
        return None, ""
    match = matches[-1]
    return match.group(1), match.group(2).strip()


async def execute_predictions(prediction: str) -> tuple[str, bool]:
    action, content = postprocess_predictions(prediction)

    if action == "code":
        code = content.strip()
        if not code:
            return "\n\n<interpreter>\nError: No Python code found\n</interpreter>\n\n", False
        async with SEMAPHORE:
            result = await execute_python(code)
            if len(result) > OPTRL_CONFIGS["max_obs_per_turn"]:
                result = result[: OPTRL_CONFIGS["max_obs_per_turn"]] + "\n...(truncated)"
        return f"\n\n<interpreter>\n{result}\n</interpreter>\n\n", False

    if action == "answer":
        return "", True

    return (
        "\nMy previous action is invalid. "
        "If I want to execute code, I should put the code between <code> and </code>. "
        "If I want to give the final answer, I should put the answer between <answer> and </answer>. "
        "Let me try again.\n",
        False,
    )


def _ensure_system_prompt_messages(
    prompt: str | list[dict[str, str]], *, system_prompt: str | None = None
) -> list[dict[str, str]]:
    if isinstance(prompt, str):
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    elif isinstance(prompt, list):
        messages = list(prompt)
    else:
        raise TypeError(f"Unsupported prompt type: {type(prompt)}")

    if messages and messages[0].get("role") == "system":
        return messages
    return [{"role": "system", "content": system_prompt or OPTRL_CONFIGS["system_prompt"]}] + messages


def _parse_answer_block(text: str) -> tuple[str | None, bool]:
    answer_matches = list(
        re.finditer(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL | re.IGNORECASE)
    )
    if not answer_matches:
        return None, False

    answer_text = answer_matches[-1].group(1)
    if re.search(r"</?answer>", answer_text, re.IGNORECASE):
        return None, False

    code_matches = list(
        re.finditer(r"'''python\s*(.*?)\s*'''", answer_text, re.DOTALL | re.IGNORECASE)
    )
    if not code_matches:
        return None, False

    code = code_matches[-1].group(1).strip()
    if not code:
        return None, False
    if re.search(r"</?(answer|code|interpreter)>", code, re.IGNORECASE):
        return None, False
    return code, True


def _extract_python_from_response(text: str) -> str | None:
    code, format_ok = _parse_answer_block(text)
    return code if format_ok else None


def _one_line(text: str | None, limit: int = 500) -> str:
    if text is None:
        return ""
    s = re.sub(r"\s+", " ", str(text)).strip()
    if len(s) <= limit:
        return s
    return s[:limit] + "...(truncated)"


def _append_pyomo_value_probe(code: str) -> str:
    suffix = (
        "\n\n"
        "try:\n"
        "    import pyomo.environ as _pyo\n"
        "    _models = [v for v in globals().values() if isinstance(v, _pyo.ConcreteModel)]\n"
        "    _model = _models[-1] if _models else None\n"
        "    _obj_val = None\n"
        "    if _model is not None:\n"
        "        _objs = list(_model.component_data_objects(_pyo.Objective, active=True))\n"
        "        if _objs:\n"
        "            _obj_val = float(_pyo.value(_objs[0]))\n"
        "    if _obj_val is not None:\n"
        "        print(f\"__SLIME_OPTIMAL_VALUE__={_obj_val}\")\n"
        "except Exception:\n"
        "    pass\n"
    )
    return code.rstrip() + suffix


def _append_gurobipy_value_probe(code: str) -> str:
    suffix = (
        "\n\n"
        "try:\n"
        "    import gurobipy as _gp\n"
        "    _models = [v for v in globals().values() if isinstance(v, _gp.Model)]\n"
        "    _model = _models[-1] if _models else None\n"
        "    _obj_val = None\n"
        "    if _model is not None:\n"
        "        _model.update()\n"
        "        if getattr(_model, 'SolCount', 0) and getattr(_model, 'ObjVal', None) is not None:\n"
        "            _obj_val = float(_model.ObjVal)\n"
        "    if _obj_val is not None:\n"
        "        print(f\"__SLIME_OPTIMAL_VALUE__={_obj_val}\")\n"
        "except Exception:\n"
        "    pass\n"
    )
    return code.rstrip() + suffix


def _get_solver(args) -> str:
    v = getattr(args, "solver", None)
    if not v:
        return "pyomo"
    s = str(v).strip().lower()
    return s or "pyomo"


def _get_system_prompt(args) -> str:
    solver = _get_solver(args)
    prompts = OPTRL_CONFIGS.get("system_prompt_by_solver") or {}
    return prompts.get(solver) or OPTRL_CONFIGS["system_prompt"]


def _append_optimal_value_probe(code: str, *, solver: str) -> str:
    s = (solver or "").strip().lower()
    if s == "gurobipy":
        return _append_gurobipy_value_probe(code)
    return _append_pyomo_value_probe(code)


async def generate(args, sample: Sample, sampling_params) -> Sample:
    assert not args.partial_rollout, "Partial rollout is not supported for this function at the moment."

    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post
    from slime.utils.processing_utils import prepare_model_inputs

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    sample.prompt = _ensure_system_prompt_messages(sample.prompt, system_prompt=_get_system_prompt(args))
    apply_chat_template_kwargs = _get_apply_chat_template_kwargs(args)
    qwen3_thinking_mode = getattr(args, "qwen3_thinking_mode", "auto")
    if qwen3_thinking_mode != "auto" and _is_qwen3_8b(getattr(args, "hf_checkpoint", None)):
        apply_chat_template_kwargs["enable_thinking"] = qwen3_thinking_mode == "thinking"
    prompt_tokens_ids, _ = prepare_model_inputs(
        sample.prompt,
        state.tokenizer,
        state.processor,
        sample.metadata,
        apply_chat_template_kwargs,
    )
    current_tokens_ids = list(prompt_tokens_ids)
    response = ""
    response_token_ids: list[int] = []
    loss_mask: list[int] = []
    rollout_log_probs = [] if OPTRL_CONFIGS["return_logprob"] else None
    output = None
    truncated_by_len = False

    model_max_context_len = _infer_model_max_context_len(state.tokenizer)
    try:
        remaining_new_tokens_budget = int(sampling_params.get("max_new_tokens", 0))
    except Exception:
        remaining_new_tokens_budget = 0

    for _turn_idx in range(OPTRL_CONFIGS["max_turns"]):
        if model_max_context_len is not None:
            remaining_completion_capacity = model_max_context_len - len(current_tokens_ids)
            if remaining_completion_capacity <= 0:
                truncated_by_len = True
                break
        else:
            remaining_completion_capacity = None

        if remaining_new_tokens_budget <= 0:
            truncated_by_len = True
            break

        turn_max_new_tokens = remaining_new_tokens_budget
        if remaining_completion_capacity is not None:
            turn_max_new_tokens = min(turn_max_new_tokens, remaining_completion_capacity)
        if turn_max_new_tokens <= 0:
            truncated_by_len = True
            break

        turn_sampling_params = dict(sampling_params)
        turn_sampling_params["max_new_tokens"] = int(turn_max_new_tokens)

        payload = {"input_ids": current_tokens_ids, "sampling_params": turn_sampling_params}
        if OPTRL_CONFIGS["return_logprob"]:
            payload["return_logprob"] = True

        output = await post(url, payload)

        if output["meta_info"]["finish_reason"]["type"] == "abort":
            sample.status = Sample.Status.ABORTED
            return sample

        cur_response = output["text"]

        if OPTRL_CONFIGS["return_logprob"]:
            if "output_token_logprobs" not in output["meta_info"]:
                raise RuntimeError(
                    "output_token_logprobs not found in output meta_info. Make sure 'return_logprob': True is set."
                )
            cur_response_token_ids = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
            cur_response_log_probs = [item[0] for item in output["meta_info"]["output_token_logprobs"]]
        else:
            cur_response = postprocess_responses(cur_response)
            cur_response_token_ids = state.tokenizer.encode(cur_response, add_special_tokens=False)

        response += cur_response
        response_token_ids += cur_response_token_ids
        current_tokens_ids += cur_response_token_ids
        loss_mask += [1] * len(cur_response_token_ids)
        remaining_new_tokens_budget -= len(cur_response_token_ids)

        if OPTRL_CONFIGS["return_logprob"]:
            rollout_log_probs += cur_response_log_probs

        if output["meta_info"]["finish_reason"]["type"] == "length":
            break

        next_obs, done = await execute_predictions(cur_response)
        if done:
            break

        obs_tokens_ids = state.tokenizer.encode(next_obs, add_special_tokens=False)
        if model_max_context_len is not None and len(current_tokens_ids) + len(obs_tokens_ids) > model_max_context_len:
            truncated_by_len = True
            break
        response += next_obs
        response_token_ids += obs_tokens_ids
        current_tokens_ids += obs_tokens_ids
        loss_mask += [0] * len(obs_tokens_ids)

        if OPTRL_CONFIGS["return_logprob"]:
            rollout_log_probs += [0.0] * len(obs_tokens_ids)
            assert len(response_token_ids) == len(
                rollout_log_probs
            ), f"Token/logp length mismatch: {len(response_token_ids)} tokens vs {len(rollout_log_probs)} logps"

    sample.tokens = current_tokens_ids
    sample.response_length = len(response_token_ids)
    sample.response = response
    sample.loss_mask = loss_mask

    if OPTRL_CONFIGS["return_logprob"]:
        sample.rollout_log_probs = rollout_log_probs if rollout_log_probs else None

    if sample.status != Sample.Status.ABORTED:
        if truncated_by_len or output is None:
            sample.status = Sample.Status.TRUNCATED
        else:
            match output["meta_info"]["finish_reason"]["type"]:
                case "length":
                    sample.status = Sample.Status.TRUNCATED
                case "abort":
                    sample.status = Sample.Status.ABORTED
                case "stop":
                    sample.status = Sample.Status.COMPLETED

    return sample


async def reward_func(args, sample, **kwargs):
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    score = 0.0
    acc = False
    pred = ""
    extracted_code = None
    exec_text = ""
    extracted_code, answer_format_ok = _parse_answer_block(sample.response)
    if answer_format_ok:
        score += OPTRL_CONFIGS["format_score"] * 2
    if "<interpreter>" in sample.response and "</interpreter>" in sample.response:
        score += OPTRL_CONFIGS["format_score"]
    if extracted_code and sample.label is not None:
        try:
            label_value = float(sample.label)
        except (TypeError, ValueError):
            label_value = None

        if label_value is not None:
            exec_result = await asyncio.to_thread(
                _execute_python_blocking,
                _append_optimal_value_probe(extracted_code, solver=_get_solver(args)),
            )
            exec_text = exec_result.to_text()
            if exec_result.returncode == 0 and exec_result.stdout:
                m = re.search(
                    r"__SLIME_OPTIMAL_VALUE__=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
                    exec_result.stdout,
                )
                if m is not None:
                    try:
                        pred_value = float(m.group(1))
                    except ValueError:
                        pred_value = None
                    if pred_value is not None:
                        pred = str(pred_value)
                        if abs(pred_value - label_value) <= 1e-3:
                            acc = True
                            score += OPTRL_CONFIGS["correctness_score"]

    try:
        debug_obj = {
            "optrl_reward": True,
            "index": sample.index,
            "group_index": sample.group_index,
            "label": sample.label,
            "score": score,
            "pred": pred,
            "acc": acc,
            "response": _one_line(sample.response, 800),
            "code": _one_line(extracted_code, 800),
            "exec": _one_line(exec_text, 800),
        }
        print(json.dumps(debug_obj, ensure_ascii=False), flush=True)
    except Exception:
        pass

    return {"score": score, "acc": acc, "pred": pred}


async def reward_func_eval(args, sample, **kwargs):
    if isinstance(sample, list):
        return await asyncio.gather(*[reward_func_eval(args, s, **kwargs) for s in sample])
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    score = 0.0
    acc = False
    pred = ""
    extracted_code = None
    exec_text = ""

    extracted_code, _ = _parse_answer_block(sample.response)
    if extracted_code and sample.label is not None:
        try:
            label_value = float(sample.label)
        except (TypeError, ValueError):
            label_value = None

        if label_value is not None:
            exec_result = await asyncio.to_thread(
                _execute_python_blocking,
                _append_optimal_value_probe(extracted_code, solver=_get_solver(args)),
            )
            exec_text = exec_result.to_text()
            if exec_result.returncode == 0 and exec_result.stdout:
                m = re.search(
                    r"__SLIME_OPTIMAL_VALUE__=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
                    exec_result.stdout,
                )
                if m is not None:
                    try:
                        pred_value = float(m.group(1))
                    except ValueError:
                        pred_value = None
                    if pred_value is not None:
                        pred = str(pred_value)
                        if abs(pred_value - label_value) <= 1e-3:
                            acc = True
                            score += OPTRL_CONFIGS["correctness_score"]

    try:
        debug_obj = {
            "optrl_reward_eval": True,
            "index": sample.index,
            "group_index": sample.group_index,
            "label": sample.label,
            "score": score,
            "pred": pred,
            "acc": acc,
            "response": _one_line(sample.response, 800),
            "code": _one_line(extracted_code, 800),
            "exec": _one_line(exec_text, 800),
        }
        print(json.dumps(debug_obj, ensure_ascii=False), flush=True)
    except Exception:
        pass

    return {"score": score, "acc": acc, "pred": pred}


def eval_generate_rollout(args, rollout_id, data_buffer, evaluation: bool = False):
    from slime.rollout.sglang_rollout import generate_rollout as _generate_rollout

    if not evaluation:
        return _generate_rollout(args, rollout_id, data_buffer, evaluation=False)

    import copy

    args_eval = copy.copy(args)
    args_eval.custom_rm_path = "core.generate_with_code.reward_func_eval"
    return _generate_rollout(args_eval, rollout_id, data_buffer, evaluation=True)
