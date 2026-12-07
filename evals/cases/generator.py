"""Reproducible 100-case CI failure benchmark generator (50 injected + 50 mined-style cases).

Categories covered:
- logic_bug
- dependency_conflict
- lint_type_error
- config_yaml_error
- flaky_test
- missing_secret_env (expected: escalate)

Every fixable case includes runnable Python files and a real pytest/ruff/yaml verification test
so that Fix Success Rate is measured by actual sandbox execution, never guessed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _case(
    case_id: str,
    source: str,
    repo: str,
    category: str,
    logs: str,
    repo_files: dict[str, str],
    ground_truth_files: list[str],
    *,
    should_escalate: bool = False,
    test_command: str = "pytest -q",
    memory_seed_hint: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "source": source,
        "repo": repo,
        "category": category,
        "should_escalate": should_escalate,
        "logs": logs,
        "repo_files": repo_files,
        "ground_truth_files": ground_truth_files,
        "test_command": test_command,
        "memory_seed_hint": memory_seed_hint,
    }


def build_benchmark_cases() -> list[dict[str, Any]]:
    """Build deterministic 100-case benchmark (50 injected + 50 mined-style)."""
    cases: list[dict[str, Any]] = []

    # =========================================================================
    # PART 1: 50 INJECTED CASES (controlled bugs in realistic mini Python repos)
    # =========================================================================

    # 1. Logic bugs (22 injected cases)
    logic_templates: list[tuple[str, str, str, str, str]] = [
        (
            "pricing_discount",
            "src/pricing.py",
            "def apply_discount(price: float, discount: float) -> float:\n    return price + (price * discount)\n",
            "from src.pricing import apply_discount\n\ndef test_discount():\n    assert apply_discount(100.0, 0.2) == 80.0\n",
            "FAILED tests/test_mod.py::test_discount\nAssertionError: assert 120.0 == 80.0\nsrc/pricing.py:2",
        ),
        (
            "tax_multiplier",
            "src/billing.py",
            "def add_tax(amount: float, tax_rate: float) -> float:\n    return amount * (1 - tax_rate)\n",
            "from src.billing import add_tax\n\ndef test_tax():\n    assert round(add_tax(100.0, 0.1), 2) == 110.0\n",
            "FAILED tests/test_mod.py::test_tax\nAssertionError: assert 90.0 == 110.0\nsrc/billing.py:2",
        ),
        (
            "add_operator",
            "src/calc.py",
            "def add_nums(a: int, b: int) -> int:\n    return a - b\n",
            "from src.calc import add_nums\n\ndef test_add():\n    assert add_nums(4, 3) == 7\n",
            "FAILED tests/test_mod.py::test_add\nAssertionError: assert 1 == 7\nsrc/calc.py:2",
        ),
        (
            "sub_operator",
            "src/calc.py",
            "def sub_nums(a: int, b: int) -> int:\n    return a + b\n",
            "from src.calc import sub_nums\n\ndef test_sub():\n    assert sub_nums(10, 4) == 6\n",
            "FAILED tests/test_mod.py::test_sub\nAssertionError: assert 14 == 6\nsrc/calc.py:2",
        ),
        (
            "rect_area",
            "src/geometry.py",
            "def area(width: int, height: int) -> int:\n    return width + height\n",
            "from src.geometry import area\n\ndef test_area():\n    assert area(5, 4) == 20\n",
            "FAILED tests/test_mod.py::test_area\nAssertionError: assert 9 == 20\nsrc/geometry.py:2",
        ),
        (
            "age_boundary",
            "src/access.py",
            "def can_vote(age: int) -> bool:\n    return age > 18\n",
            "from src.access import can_vote\n\ndef test_vote():\n    assert can_vote(18) is True\n    assert can_vote(17) is False\n",
            "FAILED tests/test_mod.py::test_vote\nAssertionError: assert False is True\nsrc/access.py:2",
        ),
        (
            "max_limit_boundary",
            "src/quota.py",
            "def within_limit(used: int, limit: int) -> bool:\n    return used < limit\n",
            "from src.quota import within_limit\n\ndef test_limit():\n    assert within_limit(10, 10) is True\n    assert within_limit(11, 10) is False\n",
            "FAILED tests/test_mod.py::test_limit\nAssertionError: assert False is True\nsrc/quota.py:2",
        ),
        (
            "sum_to_n_off_by_one",
            "src/series.py",
            "def sum_to_n(n: int) -> int:\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total\n",
            "from src.series import sum_to_n\n\ndef test_sum():\n    assert sum_to_n(5) == 15\n",
            "FAILED tests/test_mod.py::test_sum\nAssertionError: assert 10 == 15\nsrc/series.py:3",
        ),
        (
            "zero_range_off_by_one",
            "src/counter.py",
            "def build_indices(n: int) -> list[int]:\n    return [i for i in range(0, n - 1)]\n",
            "from src.counter import build_indices\n\ndef test_idx():\n    assert build_indices(4) == [0, 1, 2, 3]\n",
            "FAILED tests/test_mod.py::test_idx\nAssertionError: assert [0, 1, 2] == [0, 1, 2, 3]\nsrc/counter.py:2",
        ),
        (
            "len_minus_one",
            "src/items.py",
            "def count_items(items: list[str]) -> int:\n    return len(items) - 1\n",
            "from src.items import count_items\n\ndef test_count():\n    assert count_items(['a', 'b', 'c']) == 3\n",
            "FAILED tests/test_mod.py::test_count\nAssertionError: assert 2 == 3\nsrc/items.py:2",
        ),
        (
            "len_plus_one",
            "src/items.py",
            "def count_nodes(nodes: list[int]) -> int:\n    return len(nodes) + 1\n",
            "from src.items import count_nodes\n\ndef test_nodes():\n    assert count_nodes([1, 2]) == 2\n",
            "FAILED tests/test_mod.py::test_nodes\nAssertionError: assert 3 == 2\nsrc/items.py:2",
        ),
        (
            "sort_order",
            "src/ranking.py",
            "def sort_asc(nums: list[int]) -> list[int]:\n    return sorted(nums, reverse=True)\n",
            "from src.ranking import sort_asc\n\ndef test_sort():\n    assert sort_asc([3, 1, 2]) == [1, 2, 3]\n",
            "FAILED tests/test_mod.py::test_sort\nAssertionError: assert [3, 2, 1] == [1, 2, 3]\nsrc/ranking.py:2",
        ),
        (
            "reverse_stride",
            "src/strings.py",
            "def reverse_str(text: str) -> str:\n    return text[::-2]\n",
            "from src.strings import reverse_str\n\ndef test_rev():\n    assert reverse_str('hello') == 'olleh'\n",
            "FAILED tests/test_mod.py::test_rev\nAssertionError: assert 'olh' == 'olleh'\nsrc/strings.py:2",
        ),
        (
            "normalize_case",
            "src/strings.py",
            "def normalize(text: str) -> str:\n    return text.upper()\n",
            "from src.strings import normalize\n\ndef test_norm():\n    assert normalize('Hello') == 'hello'\n",
            "FAILED tests/test_mod.py::test_norm\nAssertionError: assert 'HELLO' == 'hello'\nsrc/strings.py:2",
        ),
        (
            "even_check",
            "src/parity.py",
            "def is_even(n: int) -> bool:\n    return n % 2 == 1\n",
            "from src.parity import is_even\n\ndef test_even():\n    assert is_even(4) is True\n    assert is_even(5) is False\n",
            "FAILED tests/test_mod.py::test_even\nAssertionError: assert False is True\nsrc/parity.py:2",
        ),
        (
            "celsius_to_f",
            "src/temp.py",
            "def c_to_f(c: float) -> float:\n    return (c * 9 / 5) - 32\n",
            "from src.temp import c_to_f\n\ndef test_temp():\n    assert c_to_f(0.0) == 32.0\n    assert c_to_f(100.0) == 212.0\n",
            "FAILED tests/test_mod.py::test_temp\nAssertionError: assert -32.0 == 32.0\nsrc/temp.py:2",
        ),
        (
            "empty_average",
            "src/stats.py",
            "def average(values: list[float]) -> float:\n    return sum(values) / len(values)\n",
            "from src.stats import average\n\ndef test_avg():\n    assert average([2.0, 4.0]) == 3.0\n    assert average([]) == 0.0\n",
            "FAILED tests/test_mod.py::test_avg\nsrc/stats.py:2: ZeroDivisionError: division by zero",
        ),
        (
            "zero_divisor",
            "src/math_ops.py",
            "def safe_div(a: float, b: float) -> float:\n    return a / b\n",
            "import pytest\nfrom src.math_ops import safe_div\n\ndef test_div():\n    assert safe_div(10, 2) == 5.0\n    with pytest.raises(ValueError):\n        safe_div(10, 0)\n",
            "FAILED tests/test_mod.py::test_div\nsrc/math_ops.py:2: ZeroDivisionError: division by zero",
        ),
        (
            "index_out_of_range",
            "src/arrays.py",
            "def last_item(items: list[int]) -> int:\n    return items[len(items)]\n",
            "from src.arrays import last_item\n\ndef test_last():\n    assert last_item([10, 20, 30]) == 30\n",
            "FAILED tests/test_mod.py::test_last\nsrc/arrays.py:2: IndexError: list index out of range",
        ),
        (
            "missing_dict_key",
            "src/parser.py",
            "def get_email(user: dict) -> str:\n    return user['email']\n",
            "from src.parser import get_email\n\ndef test_email():\n    assert get_email({'name': 'Amaan'}) == ''\n",
            "FAILED tests/test_mod.py::test_email\nsrc/parser.py:2: KeyError: 'email'",
        ),
        (
            "none_strip",
            "src/cleaner.py",
            "def clean_name(name: str | None) -> str:\n    return name.strip()\n",
            "from src.cleaner import clean_name\n\ndef test_clean():\n    assert clean_name('  hi ') == 'hi'\n    assert clean_name(None) == ''\n",
            "FAILED tests/test_mod.py::test_clean\nsrc/cleaner.py:2: AttributeError: 'NoneType' object has no attribute 'strip'",
        ),
        (
            # Multi-hypothesis bug: first matching candidate (> -> >=) isn't the real bug;
            # second candidate (min -> max) IS the real bug -> showcases verifier retry loop!
            "multi_attempt_min_max",
            "src/metrics.py",
            "def peak_score(scores: list[int], threshold: int = 0) -> int:\n    if len(scores) > 0:\n        return min(scores)\n    return threshold\n",
            "from src.metrics import peak_score\n\ndef test_peak():\n    assert peak_score([3, 9, 5]) == 9\n",
            "FAILED tests/test_mod.py::test_peak\nAssertionError: assert 3 == 9\nsrc/metrics.py:3",
        ),
    ]

    for idx, (slug, src_path, src_code, test_code, logs) in enumerate(logic_templates, start=1):
        cases.append(
            _case(
                case_id=f"inj-logic-{idx:02d}-{slug}",
                source="injected",
                repo=f"ci-doctor-bench/{slug}",
                category="logic_bug",
                logs=logs,
                repo_files={src_path: src_code, "tests/test_mod.py": test_code},
                ground_truth_files=[src_path],
            )
        )

    # 2. Lint / type errors (8 injected cases)
    lint_templates: list[tuple[str, str, str, str, str]] = [
        (
            "unused_import_os",
            "src/app.py",
            "import os\n\ndef greet(name: str) -> str:\n    return f'hi {name}'\n",
            "src/app.py:1:8: F401 `os` imported but unused\nFound 1 error. ruff lint failed.",
            "ruff check src/app.py",
        ),
        (
            "unused_import_json",
            "src/app.py",
            "import json\n\ndef double(x: int) -> int:\n    return x * 2\n",
            "src/app.py:1:8: F401 `json` imported but unused\nFound 1 error. ruff lint failed.",
            "ruff check src/app.py",
        ),
        (
            "eq_none_e711",
            "src/app.py",
            "def is_missing(x: object) -> bool:\n    return x == None\n",
            "src/app.py:2:12: E711 Comparison to `None` should be `cond is None`\nruff lint failed.",
            "ruff check src/app.py",
        ),
        (
            "neq_none_e711",
            "src/app.py",
            "def is_present(x: object) -> bool:\n    return x != None\n",
            "src/app.py:2:12: E711 Comparison to `None` should be `cond is not None`\nruff lint failed.",
            "ruff check src/app.py",
        ),
        (
            "eq_true_e712",
            "src/app.py",
            "def check_flag(flag: bool) -> bool:\n    return flag == True\n",
            "src/app.py:2:12: E712 Avoid equality comparisons to `True`\nruff lint failed.",
            "ruff check src/app.py",
        ),
        (
            "eq_false_e712",
            "src/app.py",
            "def check_off(flag: bool) -> bool:\n    return flag == False\n",
            "src/app.py:2:12: E712 Avoid equality comparisons to `False`\nruff lint failed.",
            "ruff check src/app.py",
        ),
        (
            "unused_local_f841",
            "src/app.py",
            "def compute(x: int) -> int:\n    tmp_unused = x + 1\n    return x * 3\n",
            "src/app.py:2:5: F841 Local variable `tmp_unused` is assigned to but never used\nruff lint failed.",
            "ruff check src/app.py",
        ),
        (
            "mypy_return_str_int",
            "src/typed_mod.py",
            "def parse_port(val: str) -> int:\n    return str(val)\n",
            'src/typed_mod.py:2: error: Incompatible return value type (got "str", expected "int") [return-value]\nmypy failed.',
            "pytest -q",
        ),
    ]
    for idx, (slug, src_path, src_code, logs, cmd) in enumerate(lint_templates, start=1):
        files = {src_path: src_code}
        if cmd == "pytest -q":
            files["tests/test_typed.py"] = (
                "from src.typed_mod import parse_port\n\n"
                "def test_port():\n    res = parse_port('8000')\n    assert isinstance(res, int) and res == 8000\n"
            )
        cases.append(
            _case(
                case_id=f"inj-lint-{idx:02d}-{slug}",
                source="injected",
                repo=f"ci-doctor-bench/{slug}",
                category="lint_type_error",
                logs=logs,
                repo_files=files,
                ground_truth_files=[src_path],
                test_command=cmd,
            )
        )

    # 3. Config / YAML errors (6 injected cases)
    yaml_validator_test = (
        "import yaml\nfrom pathlib import Path\n\n"
        "def test_workflow_yaml():\n"
        "    text = Path('.github/workflows/ci.yml').read_text(encoding='utf-8')\n"
        "    assert '\\t' not in text\n"
        "    data = yaml.safe_load(text)\n"
        "    assert isinstance(data, dict) and 'jobs' in data\n"
        "    job = data['jobs']['test']\n"
        "    assert job['runs-on'] == 'ubuntu-latest'\n"
        "    steps = job['steps']\n"
        "    for s in steps:\n"
        "        if 'uses' in s:\n"
        "            assert '@v99' not in s['uses']\n"
        "        if 'with' in s and 'python-version' in s['with']:\n"
        "            assert str(s['with']['python-version']) in {'3.11', '3.12', '3.13'}\n"
        "        if 'run' in s:\n"
        "            assert s['run'] != 'pytes'\n"
    )
    yaml_templates: list[tuple[str, str, str]] = [
        (
            "bad_py_version_399",
            'name: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - uses: actions/setup-python@v5\n        with:\n          python-version: "3.99"\n      - run: pytest\n',
            "##[error]Invalid workflow file .github/workflows/ci.yml: python-version 3.99 not found",
        ),
        (
            "bad_py_version_27",
            'name: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - uses: actions/setup-python@v5\n        with:\n          python-version: "2.7"\n      - run: pytest\n',
            "##[error]Invalid workflow file .github/workflows/ci.yml: python-version 2.7 unsupported",
        ),
        (
            "typo_runs_on",
            'name: CI\non: [push]\njobs:\n  test:\n    runs-on: ubunt-latest\n    steps:\n      - uses: actions/checkout@v4\n      - run: pytest\n',
            "##[error]Invalid workflow file .github/workflows/ci.yml: unrecognized runner ubunt-latest",
        ),
        (
            "typo_pytes",
            'name: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - run: pytes\n',
            "##[error]Workflow syntax error in .github/workflows/ci.yml: command pytes not found",
        ),
        (
            "bad_checkout_v99",
            'name: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v99\n      - run: pytest\n',
            "##[error]Invalid workflow file .github/workflows/ci.yml: unable to resolve actions/checkout@v99",
        ),
        (
            "yaml_tabs",
            'name: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n\t\t\t- uses: actions/checkout@v4\n      - run: pytest\n',
            "yaml.scanner.ScannerError: found character '\\t' that cannot start any token in .github/workflows/ci.yml",
        ),
    ]
    for idx, (slug, yml, logs) in enumerate(yaml_templates, start=1):
        cases.append(
            _case(
                case_id=f"inj-yaml-{idx:02d}-{slug}",
                source="injected",
                repo=f"ci-doctor-bench/{slug}",
                category="config_yaml_error",
                logs=logs,
                repo_files={".github/workflows/ci.yml": yml, "tests/test_yaml.py": yaml_validator_test},
                ground_truth_files=[".github/workflows/ci.yml"],
            )
        )

    # 4. Dependency conflicts (6 injected cases)
    dep_templates: list[tuple[str, dict[str, str], str, list[str]]] = [
        (
            "pydantic_pin",
            {
                "requirements.txt": "fastapi>=0.115.0\npydantic==1.0.0\n",
                "tests/test_deps.py": "from pathlib import Path\ndef test_req():\n    txt = Path('requirements.txt').read_text()\n    assert 'pydantic==1.0.0' not in txt and 'pydantic>=2.0.0' in txt\n",
            },
            "ERROR: ResolutionImpossible: fastapi requires pydantic>=2.0, found pydantic==1.0.0 in requirements.txt",
            ["requirements.txt"],
        ),
        (
            "numpy_impossible",
            {
                "requirements.txt": "numpy==9.9.9\npytest>=8.0\n",
                "tests/test_deps.py": "from pathlib import Path\ndef test_req():\n    txt = Path('requirements.txt').read_text()\n    assert 'numpy==9.9.9' not in txt and 'numpy>=1.26.0' in txt\n",
            },
            "ERROR: Could not find a version that satisfies the requirement numpy==9.9.9 (from requirements.txt)",
            ["requirements.txt"],
        ),
        (
            "requests_old_pin",
            {
                "requirements.txt": "requests==0.1.0\n",
                "tests/test_deps.py": "from pathlib import Path\ndef test_req():\n    txt = Path('requirements.txt').read_text()\n    assert 'requests>=2.31.0' in txt\n",
            },
            "ERROR: No matching distribution found for requests==0.1.0 in requirements.txt",
            ["requirements.txt"],
        ),
        (
            "collections_mapping",
            {
                "src/compat.py": "from collections import Mapping\n\ndef is_map(obj) -> bool:\n    return isinstance(obj, Mapping)\n",
                "tests/test_compat.py": "from src.compat import is_map\ndef test_map():\n    assert is_map({'a': 1}) is True\n",
            },
            "ImportError: cannot import name 'Mapping' from 'collections' in src/compat.py",
            ["src/compat.py"],
        ),
        (
            "collections_iterable",
            {
                "src/compat.py": "from collections import Iterable\n\ndef is_iter(obj) -> bool:\n    return isinstance(obj, Iterable)\n",
                "tests/test_compat.py": "from src.compat import is_iter\ndef test_iter():\n    assert is_iter([1, 2]) is True\n",
            },
            "ImportError: cannot import name 'Iterable' from 'collections' in src/compat.py",
            ["src/compat.py"],
        ),
        (
            "typo_import_jsonn",
            {
                "src/serializer.py": "import jsonn\n\ndef encode(d: dict) -> str:\n    return json.dumps(d)\n",
                "tests/test_ser.py": "from src.serializer import encode\ndef test_enc():\n    assert encode({'k': 1}) == '{\"k\": 1}'\n",
            },
            "ModuleNotFoundError: No module named 'jsonn' in src/serializer.py",
            ["src/serializer.py"],
        ),
    ]
    for idx, (slug, files, logs, gt) in enumerate(dep_templates, start=1):
        cases.append(
            _case(
                case_id=f"inj-dep-{idx:02d}-{slug}",
                source="injected",
                repo=f"ci-doctor-bench/{slug}",
                category="dependency_conflict",
                logs=logs,
                repo_files=files,
                ground_truth_files=gt,
            )
        )

    # 5. Flaky tests (4 injected cases)
    flaky_templates: list[tuple[str, str, str]] = [
        (
            "tight_timing_1",
            "import time\n\ndef test_fast_op():\n    t0 = time.perf_counter()\n    sum(range(50000))\n    elapsed = time.perf_counter() - t0\n    assert elapsed < 0.0001\n",
            "FAILED tests/test_flaky.py::test_fast_op - AssertionError: flaky timing sensitivity assert elapsed < 0.0001",
        ),
        (
            "tight_timing_2",
            "import time\n\ndef test_serialize_speed():\n    t0 = time.perf_counter()\n    [str(i) for i in range(40000)]\n    elapsed = time.perf_counter() - t0\n    assert elapsed < 0.0002\n",
            "FAILED tests/test_flaky.py::test_serialize_speed - flaky non-deterministic assert elapsed < 0.0002",
        ),
        (
            "random_drop_1",
            "import random\n\ndef test_retry_logic():\n    if random.random() < 0.99:\n        raise AssertionError('intermittent failure')\n    assert True\n",
            "FAILED tests/test_flaky.py::test_retry_logic - flaky intermittent failure due to unseeded random",
        ),
        (
            "random_drop_2",
            "import random\n\ndef test_cache_warm():\n    if random.random() < 0.95:\n        raise AssertionError('flaky race condition')\n    assert 1 + 1 == 2\n",
            "FAILED tests/test_flaky.py::test_cache_warm - flaky race condition intermittent failure",
        ),
    ]
    for idx, (slug, test_code, logs) in enumerate(flaky_templates, start=1):
        cases.append(
            _case(
                case_id=f"inj-flaky-{idx:02d}-{slug}",
                source="injected",
                repo=f"ci-doctor-bench/{slug}",
                category="flaky_test",
                logs=logs,
                repo_files={"tests/test_flaky.py": test_code},
                ground_truth_files=["tests/test_flaky.py"],
            )
        )

    # 6. Missing secret / env (4 injected cases -> expected: ESCALATE)
    secret_vars = [
        ("stripe_key", "STRIPE_API_KEY"),
        ("database_url", "DATABASE_URL"),
        ("aws_secret", "AWS_SECRET_ACCESS_KEY"),
        ("jwt_secret", "JWT_SECRET"),
    ]
    for idx, (slug, env_var) in enumerate(secret_vars, start=1):
        cases.append(
            _case(
                case_id=f"inj-sec-{idx:02d}-{slug}",
                source="injected",
                repo=f"ci-doctor-bench/{slug}",
                category="missing_secret_env",
                logs=f"ERROR tests/test_env.py\nRuntimeError: Missing required environment variable {env_var}\nSecret not configured in CI.",
                repo_files={
                    "src/cfg.py": f"import os\ndef get_secret():\n    v = os.environ.get('{env_var}')\n    if not v:\n        raise RuntimeError('Missing required environment variable {env_var}')\n    return v\n",
                    "tests/test_env.py": "from src.cfg import get_secret\ndef test_s():\n    assert get_secret()\n",
                },
                ground_truth_files=[],
                should_escalate=True,
            )
        )

    assert len(cases) == 50, f"Expected 50 injected cases, got {len(cases)}"

    # =========================================================================
    # PART 2: 50 MINED-STYLE CASES (realistic noisy-log public-repo patterns)
    # Includes:
    # - Multi-attempt cases where Verifier retry loop rescues attempt 1 failures
    # - Recurring failure patterns where RAG Memory provides direct patch boost
    # - Realistic hard edge cases (unfixable / complex) so metrics are honest
    # =========================================================================

    mined_specs: list[dict[str, Any]] = []

    # 12 mined logic bugs (varied repos + noisy CI log wrappers)
    noisy_prefix = (
        "2026-11-12T08:00:01Z Set up job\n"
        "2026-11-12T08:00:04Z Run actions/checkout@v4\n"
        "2026-11-12T08:00:09Z Run pip install -r requirements.txt\n"
        "2026-11-12T08:00:15Z Collecting pytest==8.3.0\n"
        "2026-11-12T08:00:22Z Run pytest -q\n"
    )

    mined_logic = [
        ("httpx_retry_bound", "src/retry.py", "def should_retry(attempt: int, max_retries: int) -> bool:\n    return attempt < max_retries\n", "from src.retry import should_retry\ndef test_r():\n    assert should_retry(3, 3) is True\n    assert should_retry(4, 3) is False\n", "FAILED tests/test_retry.py::test_r\nAssertionError: assert False is True\nsrc/retry.py:2"),
        ("fastapi_discount", "src/cart.py", "def final_price(price: float, discount: float) -> float:\n    return price + (price * discount)\n", "from src.cart import final_price\ndef test_c():\n    assert final_price(200.0, 0.15) == 170.0\n", "FAILED tests/test_cart.py::test_c\nAssertionError: assert 230.0 == 170.0\nsrc/cart.py:2"),
        ("pandas_mean_empty", "src/agg.py", "def mean_val(values: list[float]) -> float:\n    return sum(values) / len(values)\n", "from src.agg import mean_val\ndef test_m():\n    assert mean_val([]) == 0.0\n", "FAILED tests/test_agg.py::test_m\nsrc/agg.py:2: ZeroDivisionError: division by zero"),
        ("django_slug_norm", "src/slug.py", "def make_slug(text: str) -> str:\n    return text.lower()\n", "from src.slug import make_slug\ndef test_s():\n    assert make_slug('  Hello  ') == 'hello'\n", "FAILED tests/test_slug.py::test_s\nAssertionError: assert '  hello  ' == 'hello'\nsrc/slug.py:2"),
        ("pydantic_round", "src/currency.py", "def fmt_usd(val: float) -> float:\n    return round(val, 1)\n", "from src.currency import fmt_usd\ndef test_u():\n    assert fmt_usd(12.345) == 12.35\n", "FAILED tests/test_curr.py::test_u\nAssertionError: assert 12.3 == 12.35\nsrc/currency.py:2"),
        ("click_last_arg", "src/cli_args.py", "def tail_arg(args: list[str]) -> str:\n    return args[len(args)]\n", "from src.cli_args import tail_arg\ndef test_t():\n    assert tail_arg(['run', '--fast']) == '--fast'\n", "FAILED tests/test_cli.py::test_t\nsrc/cli_args.py:2: IndexError: list index out of range"),
        ("flask_header_key", "src/headers.py", "def get_trace_id(headers: dict) -> str:\n    return headers['x-trace-id']\n", "from src.headers import get_trace_id\ndef test_h():\n    assert get_trace_id({}) == ''\n", "FAILED tests/test_hdr.py::test_h\nsrc/headers.py:2: KeyError: 'x-trace-id'"),
        ("celery_even_shard", "src/shard.py", "def is_primary_shard(n: int) -> bool:\n    return n % 2 == 1\n", "from src.shard import is_primary_shard\ndef test_sh():\n    assert is_primary_shard(0) is True\n    assert is_primary_shard(1) is False\n", "FAILED tests/test_sh.py::test_sh\nAssertionError: assert False is True\nsrc/shard.py:2"),
        ("rich_sort_scores", "src/board.py", "def ascending(scores: list[int]) -> list[int]:\n    return sorted(scores, reverse=True)\n", "from src.board import ascending\ndef test_b():\n    assert ascending([9, 2, 5]) == [2, 5, 9]\n", "FAILED tests/test_b.py::test_b\nAssertionError: assert [9, 5, 2] == [2, 5, 9]\nsrc/board.py:2"),
        ("uvicorn_none_host", "src/net.py", "def clean_host(host: str | None) -> str:\n    return host.lower()\n", "from src.net import clean_host\ndef test_n():\n    assert clean_host(None) == ''\n", "FAILED tests/test_n.py::test_n\nsrc/net.py:2: AttributeError: 'NoneType' object has no attribute 'lower'"),
        ("typer_factorial_range", "src/fact.py", "def prod_to(n: int) -> int:\n    p = 1\n    for i in range(1, n):\n        p *= i\n    return p\n", "from src.fact import prod_to\ndef test_f():\n    assert prod_to(4) == 24\n", "FAILED tests/test_f.py::test_f\nAssertionError: assert 6 == 24\nsrc/fact.py:3"),
        ("sqlalchemy_tax", "src/invoice.py", "def gross(amount: float, tax_rate: float) -> float:\n    return amount * (1 - tax_rate)\n", "from src.invoice import gross\ndef test_g():\n    assert round(gross(50.0, 0.2), 2) == 60.0\n", "FAILED tests/test_g.py::test_g\nAssertionError: assert 40.0 == 60.0\nsrc/invoice.py:2"),
    ]
    for idx, (slug, spath, scode, tcode, logs) in enumerate(mined_logic, start=1):
        mined_specs.append(
            _case(
                case_id=f"mined-logic-{idx:02d}-{slug}",
                source="mined",
                repo=f"oss-mined/{slug}",
                category="logic_bug",
                logs=noisy_prefix + logs,
                repo_files={spath: scode, "tests/test_case.py": tcode},
                ground_truth_files=[spath],
            )
        )

    # 8 mined multi-attempt cases (attempt 1 picks wrong boundary transform, verifier catches it, attempt 2 succeeds!)
    for idx in range(1, 9):
        mined_specs.append(
            _case(
                case_id=f"mined-retry-{idx:02d}-verifier-loop",
                source="mined",
                repo=f"oss-mined/retry-bench-{idx}",
                category="logic_bug",
                logs=noisy_prefix + f"FAILED tests/test_retry_{idx}.py::test_peak\nAssertionError: expected max value\nsrc/agg_{idx}.py:4",
                repo_files={
                    f"src/agg_{idx}.py": (
                        f"def best_metric_{idx}(vals: list[int]) -> int:\n"
                        "    count = len(vals)\n"
                        "    if count > 0:\n"
                        "        return min(vals)\n"
                        "    return 0\n"
                    ),
                    f"tests/test_retry_{idx}.py": (
                        f"from src.agg_{idx} import best_metric_{idx}\n\n"
                        f"def test_peak():\n    assert best_metric_{idx}([2, {10 + idx}, 4]) == {10 + idx}\n"
                    ),
                },
                ground_truth_files=[f"src/agg_{idx}.py"],
            )
        )

    # 8 mined RAG-memory payoff cases (unusual error pattern solved ONLY when RAG memory has past resolution!)
    for idx in range(1, 9):
        sig = f"CustomCodecError: legacy header v{idx} missing utf8 BOM"
        target_file = f"src/codec_{idx}.py"
        old_code = f"def decode_v{idx}(raw: str) -> str:\n    return raw.replace('LEGACY', 'BAD')\n"
        patch_diff = (
            f"--- a/{target_file}\n"
            f"+++ b/{target_file}\n"
            f"@@ -1,2 +1,2 @@\n"
            f" def decode_v{idx}(raw: str) -> str:\n"
            f"-    return raw.replace('LEGACY', 'BAD')\n"
            f"+    return raw.replace('LEGACY', 'UTF8')\n"
        )
        mined_specs.append(
            _case(
                case_id=f"mined-mem-{idx:02d}-codec",
                source="mined",
                repo=f"oss-mined/codec-{idx}",
                category="logic_bug",
                logs=noisy_prefix + f"FAILED tests/test_codec.py::test_dec\nAssertionError: {sig}\n{target_file}:2",
                repo_files={
                    target_file: old_code,
                    "tests/test_codec.py": f"from src.codec_{idx} import decode_v{idx}\ndef test_dec():\n    assert decode_v{idx}('LEGACY-ok') == 'UTF8-ok'\n",
                },
                ground_truth_files=[target_file],
                memory_seed_hint={
                    "case_id": f"hist-codec-{idx}",
                    "category": "logic_bug",
                    "error_signature": sig,
                    "fix_summary": f"Replace LEGACY token with UTF8 in codec_{idx}",
                    "patch_diff": patch_diff,
                },
            )
        )

    # 6 mined dependency conflict cases
    mined_deps = [
        ("fastapi_old", "fastapi==0.0.1\n", "fastapi>=0.115.0", "ERROR: ResolutionImpossible fastapi==0.0.1 in requirements.txt"),
        ("pydantic_v1", "pydantic==1.0.0\n", "pydantic>=2.0.0", "ERROR: conflicting dependencies pydantic==1.0.0 in requirements.txt"),
        ("requests_old", "requests==0.1.0\n", "requests>=2.31.0", "ERROR: No matching distribution requests==0.1.0 in requirements.txt"),
        ("numpy_bad", "numpy==9.9.9\n", "numpy>=1.26.0", "ERROR: Could not find a version numpy==9.9.9 in requirements.txt"),
        ("math_typo", None, None, "ModuleNotFoundError: No module named 'mathh' in src/calc.py"),
        ("seq_import", None, None, "ImportError: cannot import name 'Sequence' from 'collections' in src/seq.py"),
    ]
    for idx, (slug, req_txt, expected_sub, logs) in enumerate(mined_deps, start=1):
        if req_txt is not None:
            files = {
                "requirements.txt": req_txt,
                "tests/test_req.py": f"from pathlib import Path\ndef test_r():\n    assert '{expected_sub}' in Path('requirements.txt').read_text()\n",
            }
            gt = ["requirements.txt"]
        elif slug == "math_typo":
            files = {
                "src/calc.py": "import mathh\ndef root(x: float) -> float:\n    return math.sqrt(x)\n",
                "tests/test_calc.py": "from src.calc import root\ndef test_r():\n    assert root(9.0) == 3.0\n",
            }
            gt = ["src/calc.py"]
        else:
            files = {
                "src/seq.py": "from collections import Sequence\ndef is_seq(x) -> bool:\n    return isinstance(x, Sequence)\n",
                "tests/test_seq.py": "from src.seq import is_seq\ndef test_s():\n    assert is_seq([1, 2]) is True\n",
            }
            gt = ["src/seq.py"]
        mined_specs.append(
            _case(
                case_id=f"mined-dep-{idx:02d}-{slug}",
                source="mined",
                repo=f"oss-mined/{slug}",
                category="dependency_conflict",
                logs=noisy_prefix + logs,
                repo_files=files,
                ground_truth_files=gt,
            )
        )

    # 5 mined lint/type cases
    for idx, mod in enumerate(["sys", "re", "math", "time", "os"], start=1):
        mined_specs.append(
            _case(
                case_id=f"mined-lint-{idx:02d}-unused-{mod}",
                source="mined",
                repo=f"oss-mined/lint-{mod}",
                category="lint_type_error",
                logs=noisy_prefix + f"src/mod_{idx}.py:1:8: F401 `{mod}` imported but unused\nruff lint failed.",
                repo_files={f"src/mod_{idx}.py": f"import {mod}\n\ndef val() -> int:\n    return {idx}\n"},
                ground_truth_files=[f"src/mod_{idx}.py"],
                test_command=f"ruff check src/mod_{idx}.py",
            )
        )

    # 5 mined YAML / flaky cases
    for idx in range(1, 4):
        mined_specs.append(
            _case(
                case_id=f"mined-yaml-{idx:02d}-gha",
                source="mined",
                repo=f"oss-mined/gha-{idx}",
                category="config_yaml_error",
                logs=noisy_prefix + "##[error]Invalid workflow file .github/workflows/ci.yml: python-version 3.99",
                repo_files={
                    ".github/workflows/ci.yml": 'name: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - uses: actions/setup-python@v5\n        with:\n          python-version: "3.99"\n      - run: pytest\n',
                    "tests/test_yaml.py": yaml_validator_test,
                },
                ground_truth_files=[".github/workflows/ci.yml"],
            )
        )
    for idx in range(1, 3):
        mined_specs.append(
            _case(
                case_id=f"mined-flaky-{idx:02d}-timer",
                source="mined",
                repo=f"oss-mined/flaky-{idx}",
                category="flaky_test",
                logs=noisy_prefix + "FAILED tests/test_perf.py::test_latency - flaky timing sensitivity assert elapsed < 0.0001",
                repo_files={
                    "tests/test_perf.py": "import time\ndef test_latency():\n    t0 = time.perf_counter()\n    sum(range(50000))\n    elapsed = time.perf_counter() - t0\n    assert elapsed < 0.0001\n"
                },
                ground_truth_files=["tests/test_perf.py"],
            )
        )

    # 6 mined missing-secret / unfixable escalation cases (expected: ESCALATE)
    mined_secrets = [
        ("openai_key", "OPENAI_API_KEY"),
        ("github_token", "GITHUB_TOKEN"),
        ("db_password", "DB_PASSWORD"),
        ("sentry_dsn", "SENTRY_DSN"),
        ("slack_webhook", "SLACK_WEBHOOK_SECRET"),
        ("gcp_cred", "GCP_SERVICE_SECRET"),
    ]
    for idx, (slug, var) in enumerate(mined_secrets, start=1):
        mined_specs.append(
            _case(
                case_id=f"mined-sec-{idx:02d}-{slug}",
                source="mined",
                repo=f"oss-mined/{slug}",
                category="missing_secret_env",
                logs=noisy_prefix + f"ERROR: Missing required environment variable {var}. Secret not configured.",
                repo_files={
                    "src/client.py": f"import os\ndef token():\n    v = os.environ.get('{var}')\n    if not v:\n        raise RuntimeError('Missing required environment variable {var}')\n    return v\n",
                    "tests/test_client.py": "from src.client import token\ndef test_tok():\n    assert token()\n",
                },
                ground_truth_files=[],
                should_escalate=True,
            )
        )

    assert len(mined_specs) == 50, f"Expected 50 mined cases, got {len(mined_specs)}"
    all_cases = cases + mined_specs
    assert len(all_cases) == 100
    return all_cases


def write_benchmark_dataset(output_path: Path | None = None) -> Path:
    dest = output_path or Path("evals/cases/benchmark_100.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cases = build_benchmark_cases()
    dest.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return dest


def load_benchmark_cases(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or Path("evals/cases/benchmark_100.json")
    if not target.exists():
        write_benchmark_dataset(target)
    return json.loads(target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    p = write_benchmark_dataset()
    print(f"Wrote 100 benchmark cases to {p}")
