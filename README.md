# npmedtech-clinical-text-bench

Small offline evaluation harness for clinical-text ML work, built as a
working demo for N P MedTech's AI/ML engineer (intern/fresher) opening:
Python + Hugging Face-style fine-tuning workflows, validated end to end
without any model downloads.

What it does:

1. **Dataset validation** (`validate_dataset`) - checks fine-tuning JSONL
   for missing ids, duplicate ids, empty text and labels outside the
   allowed triage set, and returns human-readable errors.
2. **Tokenizer coverage** (`tokenize`, `coverage_report`) - a deterministic
   offline tokenizer (BPE stand-in) that reports out-of-vocabulary rate and
   fertility against a clinical vocabulary, the same numbers you would
   watch before fine-tuning on domain text.
3. **Triage metrics** (`classification_metrics`, `keyword_baseline`) -
   per-label precision/recall/F1 and accuracy for note-to-department
   triage, with a tiny keyword baseline scored on the bundled fixture
   (`fixtures/clinical_notes.jsonl`, 8 synthetic notes, 4 departments).

## Run

```bash
python -m unittest discover -s tests -v   # 16 tests
```

No dependencies beyond the Python 3 standard library.

Built by Siva Dheeraj (github.com/Sivadheeraj5356) as a company-specific
proof of work; the fixture data is synthetic and for evaluation only.
