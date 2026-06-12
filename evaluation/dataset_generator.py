def generate_eval_dataset() -> list[dict[str, str]]:
    return [
        {
            "question": "What does the document describe?",
            "ground_truth": "Use domain-specific answers from your corpus.",
        }
    ]
