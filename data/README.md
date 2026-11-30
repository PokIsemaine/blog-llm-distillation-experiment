# Data

The experiment uses
[`HuggingFaceTB/Countdown-Task-GOLD`](https://huggingface.co/datasets/HuggingFaceTB/Countdown-Task-GOLD)
at revision `a858e1a9b61f8687b5ecd513566499dcdfea5c39`.

The repository does not vendor the dataset. `data/manifest.json` records the
revision, file paths, byte sizes, and checksums used by the split script.

The `all` configuration has 80,000 training prompts. The
`verified_Qwen3-4B-Instruct-2507` configuration has 27,667 prompts with a
correct teacher completion. The experiment uses the verified configuration
for fixed-prefix arms and the prompt-only `all` configuration for student
rollouts.

The dataset is public. Check the upstream dataset card before redistributing
derived prompt lists or completions.
