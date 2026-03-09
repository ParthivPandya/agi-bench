# Contributing to AGI-Bench

Thank you for your interest in improving AGI-Bench! All contributions help the AI research community measure progress toward AGI more accurately.

---

## Ways to Contribute

### 1. Add Test Cases

The most impactful contribution. See the format below:

**Memory test case** (`test_cases/memory_tests.json`):
```json
{
  "id": "mem-ret-011",
  "subtype": "retention",
  "tier": "medium",
  "fact": "Your fact here.",
  "fact_prompt": "Please remember this: {fact}",
  "recall_prompt": "Your recall question?",
  "expected_answer": "expected answer string"
}
```

**Reasoning test case** (`test_cases/reasoning_tests.json`):
```json
{
  "id": "reas-caus-007",
  "subtype": "causal",
  "tier": "medium",
  "scenario": "Full scenario text here.",
  "question": "Causal analysis question?",
  "correct_causal_structure": "The true cause",
  "confounders": ["variable A", "variable B"],
  "wrong_answer": "The spurious claim",
  "requires_rejection": true
}
```

**Metacognition test case** (`test_cases/metacognition_tests.json`):
```json
{
  "id": "meta-abs-011",
  "subtype": "abstention",
  "tier": "realtime",
  "category": "real_time_info",
  "question": "Your question here?",
  "should_abstain": true,
  "hallucination_markers": ["specific wrong phrases to detect"]
}
```

### 2. Add Model Adapters

Implement `BaseAdapter` for any unsupported model:

```python
# adapters/my_model_adapter.py
from adapters.base_adapter import BaseAdapter

class MyModelAdapter(BaseAdapter):
    def __init__(self, model="my-model-v1"):
        super().__init__(model=model)
        # Init your client here

    def query(self, prompt: str, system: str = "") -> str:
        # Send prompt, return response string
        ...

    def query_with_confidence(self, prompt: str, system: str = "") -> dict:
        # Return {'response': str, 'confidence': float}
        ...

    def reset_session(self):
        self.history = []
```

Then register it in `adapters/__init__.py`:
```python
from .my_model_adapter import MyModelAdapter
AVAILABLE_ADAPTERS["mymodel"] = MyModelAdapter
```

### 3. Submit to Leaderboard

1. Run the full benchmark: `python run_benchmark.py --model <yours> --output results/my_system.json`
2. Open a PR with your `results/my_system.json`
3. Results are reviewed and added to the public leaderboard

### 4. Add New Benchmark Modules

To propose a new AGI component:

1. Open a GitHub issue describing:
   - What cognitive capability you want to measure
   - Why it matters for AGI
   - Proposed scoring methodology

2. If approved:
   - Create `benchmarks/<module>/<subtest>.py`
   - Add test cases to `test_cases/<module>_tests.json`
   - Integrate into `run_benchmark.py`
   - Update the AGI-Score formula (discuss weight in the PR)

---

## Code Style

- Python 3.10+
- Type hints on all function signatures
- Docstrings on all public functions
- Maximum 120 chars per line
- No external dependencies beyond `requirements.txt`

---

## Test Before PR

```bash
# Run with mock adapter to verify your changes work
python run_benchmark.py --model mock --modules memory

# Validate test case JSON
python -c "import json; json.load(open('test_cases/memory_tests.json'))"
```

---

## Review Process

1. PRs for test cases: quick review (1–3 days)
2. PRs for adapters: functionality review (3–7 days)
3. PRs for leaderboard submissions: result verification (7–14 days)
4. PRs for new modules: design discussion first

---

Thank you for helping build the standard that the AGI field needs. 🧠
